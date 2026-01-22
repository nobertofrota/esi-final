"""
pipeline.py (pms-data) - FAST PMS (Git numstat)
Pipeline PMS rápido (Predição de Mudança de Software) por ARQUIVO,
usando repos de domínio financeiro e extração via `git log --numstat`.

- Unidade de análise: ARQUIVO
- Features: contagens/linhas/autores no histórico + features de caminho
- Label: will_change (arquivo muda na janela futura)
- Fonte: repositórios open-source financeiros (GitHub)

Executar:
  python pipeline.py
"""

import json
import logging
import subprocess
import traceback
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ============================================================
# CONFIG
# ============================================================
REPOSITORIOS = [
    "freqtrade/freqtrade",   # trading bot (Python)
]

DATA_DIR = Path("data")
CLONE_DIR = DATA_DIR / "repos"
CACHE_DIR = DATA_DIR / "cache"

RAW_OUT = DATA_DIR / "pms_raw.csv"
TRF_OUT = DATA_DIR / "pms_trf.csv"

TRANSFORMED_DIR = DATA_DIR / "transformed"
MODEL_DIR = TRANSFORMED_DIR / "modeling"

for p in [DATA_DIR, CLONE_DIR, CACHE_DIR, TRANSFORMED_DIR, MODEL_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Janela temporal (PMS)
HISTORY_DAYS = 14
FUTURE_DAYS = 7

# Quantidade de janelas
MAX_WINDOWS_PER_REPO = 3

# Step entre janelas
STEP_DAYS = FUTURE_DAYS

# Limite de arquivos por janela
MAX_FILES_PER_WINDOW = 5000

# Extensões de código (filtra ruído)
ONLY_CODE_EXTENSIONS = {".py", ".java", ".js", ".ts", ".go", ".rb", ".php", ".cs", ".cpp", ".c"}

# Shallow clone: só histórico recente
SHALLOW_BUFFER_DAYS = 14

# Cache dos “commits numstat” por repo
CACHE_NUMSTAT = True


# ============================================================
# LOGGER
# ============================================================
def setup_logger() -> logging.Logger:
    logger = logging.getLogger("pms-pipeline-git")
    logger.setLevel(logging.DEBUG)

    for h in list(logger.handlers):
        logger.removeHandler(h)

    fh = logging.FileHandler("pipeline.log", mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
    logger.addHandler(fh)

    return logger


# ============================================================
# HELPERS
# ============================================================
def _repo_to_local_path(repo_slug: str) -> Path:
    return CLONE_DIR / repo_slug.split("/")[1]


def _run(cmd: List[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _ensure_git_available():
    _run(["git", "--version"])


def _ensure_repo_cloned(repo_slug: str, logger: logging.Logger, shallow_since: datetime) -> Path:
    """
    Clona com shallow-since (rápido). Se já existir, faz fetch raso do período.
    """
    local_path = _repo_to_local_path(repo_slug)
    url = f"https://github.com/{repo_slug}.git"

    since_str = shallow_since.strftime("%Y-%m-%d")

    if (local_path / ".git").exists():
        try:
            logger.debug(f"Atualizando repo (shallow) {repo_slug} desde {since_str} ...")
            _run(["git", "fetch", "--shallow-since", since_str, "--no-tags", "origin"], cwd=local_path)
        except Exception as e:
            logger.debug(f"[WARN] fetch shallow falhou ({repo_slug}): {e}")
        return local_path

    if local_path.exists():
        for child in local_path.glob("*"):
            if child.is_file():
                child.unlink(missing_ok=True)

    logger.debug(f"Clonando repo {repo_slug} (shallow desde {since_str}) em {local_path} ...")
    _run([
        "git", "clone",
        "--no-tags",
        "--filter=blob:none",
        "--shallow-since", since_str,
        url,
        str(local_path)
    ])
    return local_path


def _is_code_file(path: str) -> bool:
    p = path.lower()
    return any(p.endswith(ext) for ext in ONLY_CODE_EXTENSIONS)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


# ============================================================
# GIT LOG NUMSTAT PARSER
# ============================================================
def _cache_file(repo_slug: str, since: datetime, until: datetime) -> Path:
    key = f"{repo_slug.replace('/', '_')}_{since.date()}_{until.date()}_numstat.json"
    return CACHE_DIR / key


def _git_log_numstat(local_repo: Path, since: datetime, until: datetime) -> str:
    since_str = since.strftime("%Y-%m-%d")
    until_str = until.strftime("%Y-%m-%d")
    pretty = "--COMMIT--%H|%ad|%an"

    cp = _run([
        "git", "log",
        f"--since={since_str}",
        f"--until={until_str}",
        "--date=iso",
        f"--pretty=format:{pretty}",
        "--numstat",
    ], cwd=local_repo)

    return cp.stdout


def _parse_numstat_log(text: str) -> List[Dict]:
    """
    Converte o output do git log em eventos por arquivo:
      {date, author, file, added, deleted}
    """
    events: List[Dict] = []
    cur_date: Optional[datetime] = None
    cur_author: str = "unknown"

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        if line.startswith("--COMMIT--"):
            payload = line[len("--COMMIT--"):]
            parts = payload.split("|", 2)
            if len(parts) >= 3:
                try:
                    cur_date = datetime.strptime(parts[1].strip(), "%Y-%m-%d %H:%M:%S %z")
                except Exception:
                    cur_date = None
                cur_author = parts[2].strip() or "unknown"
            continue

        parts = line.split("\t")
        if len(parts) != 3 or cur_date is None:
            continue

        a_raw, d_raw, path = parts
        if not path:
            continue

        # filtro de código
        if not _is_code_file(path):
            continue

        added = 0 if a_raw == "-" else int(a_raw) if a_raw.isdigit() else 0
        deleted = 0 if d_raw == "-" else int(d_raw) if d_raw.isdigit() else 0

        events.append({
            "date": _to_utc(cur_date).isoformat(),
            "author": cur_author,
            "file": path.replace("\\", "/"),
            "added": added,
            "deleted": deleted,
        })

    return events


def _load_or_build_events(repo_slug: str, local_repo: Path, since: datetime, until: datetime, logger: logging.Logger) -> List[Dict]:
    cfile = _cache_file(repo_slug, since, until)
    if CACHE_NUMSTAT and cfile.exists():
        try:
            with open(cfile, "r", encoding="utf-8") as f:
                events = json.load(f)
            logger.debug(f"[CACHE] eventos numstat ({repo_slug}): {len(events)}")
            return events
        except Exception:
            pass

    logger.debug(f"Extraindo numstat via git log ({repo_slug}) {since.date()}..{until.date()} ...")
    txt = _git_log_numstat(local_repo, since, until)
    events = _parse_numstat_log(txt)

    if CACHE_NUMSTAT:
        try:
            with open(cfile, "w", encoding="utf-8") as f:
                json.dump(events, f, ensure_ascii=False)
        except Exception:
            pass

    logger.debug(f"Eventos extraídos ({repo_slug}): {len(events)}")
    return events


# ============================================================
# STEP-1: EXTRACT RAW (PMS) - rápido
# ============================================================
def extract_pms_records_for_repo(repo_slug: str, logger: logging.Logger) -> List[Dict]:
    now = datetime.now(timezone.utc)

    total_needed = (HISTORY_DAYS + FUTURE_DAYS) + STEP_DAYS * (MAX_WINDOWS_PER_REPO - 1) + SHALLOW_BUFFER_DAYS
    shallow_since = now - timedelta(days=total_needed)

    local_repo = _ensure_repo_cloned(repo_slug, logger, shallow_since=shallow_since)

    total_span = timedelta(days=HISTORY_DAYS + FUTURE_DAYS)
    step = timedelta(days=STEP_DAYS)

    base_start = now - total_span - step * (MAX_WINDOWS_PER_REPO - 1)

    windows: List[Tuple[datetime, datetime, datetime]] = []
    for w in range(MAX_WINDOWS_PER_REPO):
        hs = base_start + step * w
        he = hs + timedelta(days=HISTORY_DAYS)
        fe = he + timedelta(days=FUTURE_DAYS)
        windows.append((hs, he, fe))

    overall_start = windows[0][0]
    overall_end = windows[-1][2]

    logger.debug(f"[{repo_slug}] Range total: {overall_start.date()}..{overall_end.date()} | janelas={len(windows)}")

    events = _load_or_build_events(repo_slug, local_repo, overall_start, overall_end, logger)

    file_stats_per_window: List[Dict[str, Dict]] = [dict() for _ in windows]
    future_changed_per_window: List[set] = [set() for _ in windows]

    for ev in events:
        try:
            ev_date = datetime.fromisoformat(ev["date"])
        except Exception:
            continue

        fname = ev["file"]
        if not fname:
            continue

        added = int(ev.get("added", 0))
        deleted = int(ev.get("deleted", 0))
        author = ev.get("author", "unknown")

        for i, (hs, he, fe) in enumerate(windows):
            if hs <= ev_date < he:
                fs = file_stats_per_window[i].setdefault(fname, {
                    "changes_count": 0,
                    "lines_added": 0,
                    "lines_removed": 0,
                    "authors": set(),
                })
                fs["changes_count"] += 1
                fs["lines_added"] += added
                fs["lines_removed"] += deleted
                fs["authors"].add(author)
            elif he <= ev_date < fe:
                future_changed_per_window[i].add(fname)

    records: List[Dict] = []
    for idx_w, (hs, he, fe) in enumerate(windows):
        file_stats = file_stats_per_window[idx_w]
        future_changed = future_changed_per_window[idx_w]

        items = list(file_stats.items())
        if len(items) > MAX_FILES_PER_WINDOW:
            items.sort(key=lambda kv: kv[1]["changes_count"], reverse=True)
            items = items[:MAX_FILES_PER_WINDOW]

        positivos = 0
        for fname, st in items:
            churn = st["lines_added"] + st["lines_removed"]
            will = int(fname in future_changed)
            positivos += will

            records.append({
                "repo": repo_slug,
                "file": fname,
                "window_start": hs.isoformat(),
                "window_end": he.isoformat(),

                "changes_count": int(st["changes_count"]),
                "lines_added": int(st["lines_added"]),
                "lines_removed": int(st["lines_removed"]),
                "churn": int(churn),

                # numstat não dá complexidade -> 0
                "complexity_sum": 0,
                "n_authors": int(len(st["authors"])),

                "will_change": will,
            })

        logger.debug(
            f"[{repo_slug}] Janela {idx_w+1}: {hs.date()}..{he.date()} | arquivos={len(items)} | positivos={positivos}"
        )

    return records


def extract_raw_dataset(logger: logging.Logger) -> pd.DataFrame:
    all_records: List[Dict] = []
    inicio = time.time()

    for idx, repo_slug in enumerate(REPOSITORIOS):
        logger.debug(f"[Step-1] ({idx+1}/{len(REPOSITORIOS)}) Repo: {repo_slug}")
        try:
            recs = extract_pms_records_for_repo(repo_slug, logger)
            all_records.extend(recs)
        except Exception:
            logger.exception(f"Erro repo {repo_slug}")
            continue

    df_raw = pd.DataFrame(all_records)
    df_raw.to_csv(RAW_OUT, index=False, encoding="utf-8")

    logger.debug(f"RAW salvo em {RAW_OUT} ({len(df_raw)} linhas)")
    logger.debug(f"Tempo Step-1: {(time.time()-inicio):.2f}s")
    return df_raw


# ============================================================
# STEP-2: TRANSFORM (com novas features)
# ============================================================
def transform_dataset(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out = out.drop_duplicates(subset=["repo", "file", "window_start", "window_end"], keep="last")

    out["window_start"] = pd.to_datetime(out["window_start"], errors="coerce", utc=True)
    out["window_end"] = pd.to_datetime(out["window_end"], errors="coerce", utc=True)

    numeric_cols = ["changes_count", "lines_added", "lines_removed", "churn", "complexity_sum", "n_authors", "will_change"]
    for c in numeric_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0)

    out["will_change"] = out["will_change"].astype(int)

    out = out[out["changes_count"] >= 1]

    # remover colunas sem variância (no seu caso complexity_sum é sempre 0)
    # (mantemos por compatibilidade, mas você pode remover no modeling se quiser)
    # out = out.drop(columns=["complexity_sum"], errors="ignore")

    for col in ["changes_count", "lines_added", "lines_removed", "churn"]:
        if out[col].notna().any():
            lim = out[col].quantile(0.995)
            out = out[out[col] <= lim]

    # =========================
    # Features derivadas originais
    # =========================
    out["churn_per_change"] = np.where(out["changes_count"] > 0, out["churn"] / out["changes_count"], 0)
    out["added_removed_ratio"] = np.where(out["lines_removed"] > 0, out["lines_added"] / out["lines_removed"], out["lines_added"])

    # =========================
    # NOVAS FEATURES (AED-driven)
    # =========================
    out["path_depth"] = out["file"].astype(str).str.count("/")

    out["is_test_file"] = (
        out["file"].astype(str).str.contains("test", case=False, regex=True).astype(int)
    )

    out["is_config_file"] = (
        out["file"].astype(str).str.contains("config|settings", case=False, regex=True).astype(int)
    )

    out["churn_per_author"] = np.where(out["n_authors"] > 0, out["churn"] / out["n_authors"], 0)

    churn_median = out["churn"].median()
    out["high_churn_single_author"] = (
        (out["churn"] > churn_median) & (out["n_authors"] == 1)
    ).astype(int)

    # =========================
    # logs
    # =========================
    for col in ["changes_count", "churn", "complexity_sum", "n_authors", "path_depth", "churn_per_author"]:
        out[f"{col}_log"] = np.log1p(out[col].clip(lower=0))

    out = out.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")
    return out.reset_index(drop=True)


# ============================================================
# STEP-3: EXPORT MODEL FILES + FULL DATASET
# ============================================================
def export_modeling_files(df_trf: pd.DataFrame):
    drop_cols = {"repo", "file", "window_start", "window_end"}
    df = df_trf.copy()

    y = df["will_change"].astype(int)

    X = df.drop(columns=[c for c in drop_cols if c in df.columns] + ["will_change"], errors="ignore")
    X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")

    y = y.loc[X.index].reset_index(drop=True)
    X = X.reset_index(drop=True)

    X.to_csv(MODEL_DIR / "X_features.csv", index=False)
    y.to_csv(MODEL_DIR / "y_target.csv", index=False)

    df_trf.to_csv(TRANSFORMED_DIR / "pms_transformed_complete.csv", index=False, encoding="utf-8")

    print(f"X_features.csv salvo em: {MODEL_DIR / 'X_features.csv'}")
    print(f"y_target.csv salvo em: {MODEL_DIR / 'y_target.csv'}")
    print(f"Dataset completo salvo em: {TRANSFORMED_DIR / 'pms_transformed_complete.csv'}")


# ============================================================
# START
# ============================================================
def start():
    logger = setup_logger()
    _ensure_git_available()

    logger.debug("[Step-1] Extraindo dataset RAW (PMS) via git numstat")
    df_raw = extract_raw_dataset(logger)
    if df_raw.empty:
        logger.debug("Nenhum dado extraído. Encerrando.")
        return

    logger.debug("[Step-2] Transformando dataset RAW -> TRF")
    df_trf = transform_dataset(df_raw)
    df_trf.to_csv(TRF_OUT, index=False, encoding="utf-8")
    logger.debug(f"TRF salvo em {TRF_OUT} ({len(df_trf)} linhas)")

    logger.debug("[Step-3] Exportando arquivos de modelagem (X/y)")
    export_modeling_files(df_trf)
    logger.debug("Pipeline PMS concluído com sucesso.")


if __name__ == "__main__":
    try:
        start()
    except Exception as e:
        print("Erro fatal no pipeline:", e)
        print(traceback.format_exc())
