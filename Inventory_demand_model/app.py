"""Inventory demand model trainer: Flask backend.

Downloads the Kaggle dataset, trains a scikit-learn model (random forest,
gradient boosting or a linear model) on a column the user picks, and serves
predictions from the saved model.

The dataset's columns aren't hard-coded. The backend inspects the CSV, suggests
a target, handles dates / categories / missing values automatically, and the
frontend builds its prediction form from whatever features were used.
"""
import json
import re
import threading
import time
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASET = "jayjoshi37/inventory-demand-forecasting-and-stockout-risk"
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
META_PATH = MODEL_DIR / "meta.json"
MODEL_DIR.mkdir(exist_ok=True)

MAX_ROWS = 100_000  # keeps training quick on a laptop; larger files are sampled
TARGET_HINTS = ["demand", "units_sold", "sales", "stockout", "stock_out", "risk"]

app = Flask(__name__)
train_lock = threading.Lock()


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


@app.errorhandler(ApiError)
def handle_api_error(err):
    return jsonify(error=err.message), err.status


@app.errorhandler(Exception)
def handle_unexpected(err):
    from werkzeug.exceptions import HTTPException

    if isinstance(err, HTTPException):
        return err
    app.logger.exception("Unhandled error")
    return jsonify(error=f"{type(err).__name__}: {err}"), 500


# --------------------------------------------------------------------------
# Dataset access
# --------------------------------------------------------------------------
_dataset_dir = None


def dataset_dir() -> Path:
    """Download the dataset once (kagglehub caches it on disk too)."""
    global _dataset_dir
    if _dataset_dir is None:
        import kagglehub

        _dataset_dir = Path(kagglehub.dataset_download(DATASET))
    return _dataset_dir


def csv_files():
    files = sorted(
        dataset_dir().rglob("*.csv"), key=lambda p: p.stat().st_size, reverse=True
    )
    if not files:
        raise ApiError("The dataset contains no CSV files.", 404)
    return files


def resolve_file(name):
    files = csv_files()
    if not name:
        return files[0]  # largest file by default
    for f in files:
        if f.name == name:
            return f
    raise ApiError(f"File '{name}' was not found in the dataset.", 404)


@lru_cache(maxsize=4)
def load_df(path: str):
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    total = len(df)
    if total > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=42).reset_index(drop=True)
    return df, total


# --------------------------------------------------------------------------
# Column helpers
# --------------------------------------------------------------------------
def norm(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def is_numeric(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def to_dt(s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce")


def find_date_cols(df):
    cols = []
    for c in df.columns:
        s = df[c]
        if is_numeric(s) or pd.api.types.is_bool_dtype(s):
            continue
        sample = s.dropna().head(200)
        if sample.empty:
            continue
        if not re.match(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", str(sample.iloc[0])):
            continue
        if to_dt(sample).notna().mean() > 0.9:
            cols.append(c)
    return cols


def is_id_like(s, name):
    n = len(s)
    if n == 0:
        return False
    unique = s.nunique(dropna=True)
    if is_numeric(s):
        return bool(re.search(r"(^|_)id$", norm(name))) and unique / n > 0.9
    return unique > 50 and unique / n > 0.5  # free text / row identifiers


def expand_dates(df, date_cols):
    """Replace each date column with year / month / day / weekday numbers."""
    out = df.copy()
    for c in date_cols:
        dt = to_dt(out[c])
        out[f"{c}_year"] = dt.dt.year
        out[f"{c}_month"] = dt.dt.month
        out[f"{c}_day"] = dt.dt.day
        out[f"{c}_dayofweek"] = dt.dt.dayofweek
        out = out.drop(columns=c)
    return out


def column_kind(s, is_date):
    if is_date:
        return "date"
    return "numeric" if is_numeric(s) else "categorical"


def suggest_target(df):
    normed = {c: norm(c) for c in df.columns}
    for hint in TARGET_HINTS:
        for c, n in normed.items():
            if hint in n and (is_numeric(df[c]) or df[c].nunique() <= 30):
                if not is_id_like(df[c], c):
                    return c
    numeric = [c for c in df.columns if is_numeric(df[c])]
    return numeric[-1] if numeric else df.columns[-1]


def detect_task(y):
    if pd.api.types.is_bool_dtype(y):
        return "classification"
    if is_numeric(y):
        if y.nunique() <= 10 and (y.dropna() % 1 == 0).all():
            return "classification"
        return "regression"
    if y.nunique() > 30:
        raise ApiError(
            "That target has too many distinct text values to classify. "
            "Pick a numeric column or one with a few categories."
        )
    return "classification"


# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------
MODEL_KINDS = ("random_forest", "gradient_boosting", "linear")


def make_estimator(kind, task):
    if kind not in MODEL_KINDS:
        raise ApiError("Unknown model type.")
    if task == "regression":
        return {
            "random_forest": RandomForestRegressor(
                n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=42
            ),
            "gradient_boosting": HistGradientBoostingRegressor(random_state=42),
            "linear": Ridge(alpha=1.0),
        }[kind]
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(random_state=42),
        "linear": LogisticRegression(max_iter=1000, class_weight="balanced"),
    }[kind]


def build_pipeline(kind, task, numeric_cols, categorical_cols):
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    max_categories=30,
                    sparse_output=False,
                ),
                categorical_cols,
            ),
        ]
    )
    return Pipeline([("prep", pre), ("model", make_estimator(kind, task))])


def prepare(df, target, exclude):
    """Return raw feature frame, target series, task type and date columns."""
    if target not in df.columns:
        raise ApiError("Pick a target column from the dataset.")
    df = df.dropna(subset=[target]).copy()
    if len(df) < 50:
        raise ApiError("Fewer than 50 rows have a value in the target column.")

    y = df[target]
    drop = {target, *exclude}
    X = df.drop(columns=[c for c in drop if c in df.columns])
    for c in X.columns:  # treat booleans as categories
        if pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(str)

    date_cols = find_date_cols(X)
    keep = []
    for c in X.columns:
        if c in date_cols:
            keep.append(c)
        elif X[c].nunique(dropna=True) > 1 and not is_id_like(X[c], c):
            keep.append(c)
    if not keep:
        raise ApiError("No usable feature columns are left. Include more columns.")

    task = detect_task(y)
    if task == "classification":
        y = y.astype(str)
    else:
        y = pd.to_numeric(y, errors="coerce")
        ok = y.notna()
        X, y = X.loc[ok], y[ok]
    return X[keep], y, task, date_cols


def describe_features(X, date_cols):
    """Raw input fields the prediction form needs (with sensible defaults)."""
    feats = []
    for c in X.columns:
        s = X[c]
        if c in date_cols:
            latest = to_dt(s).max()
            feats.append(
                {
                    "name": c,
                    "kind": "date",
                    "default": "" if pd.isna(latest) else latest.strftime("%Y-%m-%d"),
                }
            )
        elif is_numeric(s):
            med = s.median()
            feats.append(
                {
                    "name": c,
                    "kind": "numeric",
                    "default": 0.0 if pd.isna(med) else round(float(med), 2),
                }
            )
        else:
            counts = s.astype(str).value_counts()
            feats.append(
                {
                    "name": c,
                    "kind": "categorical",
                    "choices": counts.index[:50].tolist(),
                    "default": counts.index[0],
                }
            )
    return feats


def to_model_frame(raw, meta):
    """Apply the exact same transformations used at training time."""
    df = expand_dates(raw, meta["date_cols"])
    for c in meta["numeric_cols"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in meta["categorical_cols"]:
        df[c] = df[c].astype(str)
    return df[meta["columns"]]


def build_charts(pipe, task, X_te, y_te, pred, class_names):
    """Small, JSON-friendly datasets that the frontend draws as charts."""
    rng = np.random.default_rng(42)
    y_arr = np.asarray(y_te)
    charts = {}

    if task == "regression":
        idx = rng.choice(len(y_arr), size=min(150, len(y_arr)), replace=False)
        charts["scatter"] = {
            "points": [[round(float(y_arr[i]), 2), round(float(pred[i]), 2)] for i in idx]
        }
    elif class_names and len(class_names) <= 8:
        cm = confusion_matrix(y_arr, pred, labels=list(range(len(class_names))))
        charts["confusion"] = {"labels": class_names, "matrix": cm.tolist()}

    try:  # which columns matter most (permutation importance on a test sample)
        sub = rng.choice(len(y_arr), size=min(400, len(y_arr)), replace=False)
        imp = permutation_importance(
            pipe, X_te.iloc[sub], y_arr[sub], n_repeats=3, random_state=42, n_jobs=1
        )
        vals = np.clip(imp.importances_mean, 0, None)
        if vals.sum() > 0:
            order = np.argsort(vals)[::-1][:8]
            charts["importance"] = [
                {"name": X_te.columns[i], "value": round(float(vals[i] / vals.sum()), 4)}
                for i in order
                if vals[i] > 0
            ]
    except Exception:
        app.logger.exception("Could not compute feature importance")
    return charts


def finite(x):
    x = float(x)
    return x if np.isfinite(x) else None


def load_meta():
    if not (MODEL_PATH.exists() and META_PATH.exists()):
        return None
    return json.loads(META_PATH.read_text())


def public_meta(meta):
    keys = (
        "task", "target", "model", "metrics", "features", "rows_train",
        "rows_test", "seconds", "file",
    )
    return {
        "trained": True,
        **{k: meta[k] for k in keys},
        "charts": meta.get("charts", {}),  # models saved before charts existed
    }


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/dataset")
def dataset_info():
    f = resolve_file(request.args.get("file"))
    df, total = load_df(str(f))
    dates = set(find_date_cols(df))
    return jsonify(
        file=f.name,
        files=[p.name for p in csv_files()],
        rows=total,
        columns=[{"name": c, "kind": column_kind(df[c], c in dates)} for c in df.columns],
        suggested_target=suggest_target(df),
    )


@app.get("/api/model")
def model_info():
    meta = load_meta()
    return jsonify(public_meta(meta) if meta else {"trained": False})


@app.post("/api/train")
def train():
    if not train_lock.acquire(blocking=False):
        raise ApiError("A model is already training. Wait for it to finish.", 409)
    try:
        body = request.get_json(silent=True) or {}
        f = resolve_file(body.get("file"))
        df, _ = load_df(str(f))
        target = body.get("target")
        kind = body.get("model", "random_forest")
        exclude = [c for c in body.get("exclude", []) if isinstance(c, str)]

        started = time.time()
        X, y, task, date_cols = prepare(df, target, exclude)
        feats = describe_features(X, date_cols)

        Xm = expand_dates(X, date_cols)
        numeric_cols = [c for c in Xm.columns if is_numeric(Xm[c])]
        categorical_cols = [c for c in Xm.columns if c not in numeric_cols]
        for c in categorical_cols:
            Xm[c] = Xm[c].astype(str)

        class_names = None
        if task == "classification":
            # Encode classes as integers (scikit-learn mishandles labels such as
            # "0"/"1" stored as text); names are mapped back when predicting.
            class_names = sorted(y.unique().tolist())
            y = y.map({c: i for i, c in enumerate(class_names)}).to_numpy()
            stratify = y if pd.Series(y).value_counts().min() >= 2 else None
        else:
            stratify = None
        X_tr, X_te, y_tr, y_te = train_test_split(
            Xm, y, test_size=0.2, random_state=42, stratify=stratify
        )

        pipe = build_pipeline(kind, task, numeric_cols, categorical_cols)
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)

        if task == "regression":
            metrics = {
                "mae": finite(mean_absolute_error(y_te, pred)),
                "rmse": finite(np.sqrt(mean_squared_error(y_te, pred))),
                "r2": finite(r2_score(y_te, pred)),
                "baseline_mae": finite(mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean()))),
            }
        else:
            metrics = {
                "accuracy": finite(accuracy_score(y_te, pred)),
                "f1": finite(f1_score(y_te, pred, average="weighted")),
            }
            if len(pipe.classes_) == 2:
                try:
                    proba = pipe.predict_proba(X_te)[:, 1]
                    metrics["roc_auc"] = finite(roc_auc_score(y_te, proba))
                except ValueError:
                    pass

        charts = build_charts(pipe, task, X_te, y_te, pred, class_names)

        meta = {
            "task": task,
            "target": target,
            "model": kind,
            "metrics": {k: v for k, v in metrics.items() if v is not None},
            "features": feats,
            "date_cols": date_cols,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "columns": list(Xm.columns),
            "class_names": class_names,
            "rows_train": int(len(X_tr)),
            "rows_test": int(len(X_te)),
            "seconds": round(time.time() - started, 1),
            "file": f.name,
            "charts": charts,
        }
        joblib.dump(pipe, MODEL_PATH)
        META_PATH.write_text(json.dumps(meta))
        return jsonify(public_meta(meta))
    finally:
        train_lock.release()


@app.post("/api/predict")
def predict():
    meta = load_meta()
    if not meta:
        raise ApiError("Train a model first.", 409)
    model = joblib.load(MODEL_PATH)

    values = (request.get_json(silent=True) or {}).get("values", {})
    row = {}
    for f in meta["features"]:
        v = values.get(f["name"])
        row[f["name"]] = np.nan if v in (None, "") else v
    X = to_model_frame(pd.DataFrame([row]), meta)

    if meta["task"] == "regression":
        return jsonify(task="regression", target=meta["target"], value=round(float(model.predict(X)[0]), 2))

    probs = model.predict_proba(X)[0]
    names = [meta["class_names"][int(i)] for i in model.classes_]
    ranked = sorted(zip(names, probs), key=lambda p: p[1], reverse=True)[:5]
    return jsonify(
        task="classification",
        target=meta["target"],
        label=str(ranked[0][0]),
        probabilities=[{"label": str(c), "probability": round(float(p), 4)} for c, p in ranked],
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
