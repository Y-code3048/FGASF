"""Participant-disjoint XGBoost fitting and out-of-fold base estimates."""
import hashlib
import os
import platform
from importlib.metadata import version
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from Dataset.data_provider import ROOT, data, folds


def matrix(rows, spec, cols):
    if spec["dataset"] == "Thomas":
        return rows[cols].to_numpy(float), None
    terms = [("sensor", "passthrough", cols)] if cols else []
    if spec["dataset"] == "Yasar":
        clock, context = "borg_time_s", ("task_id", "load_range")
    else:
        clock, context = "endpoint_s", ("joint", "static_dynamic")
    terms.append(("elapsed", "passthrough", [clock]))
    for name in context:
        terms.append((name, OneHotEncoder(handle_unknown="ignore", sparse_output=False), [name]))
    ct = ColumnTransformer(terms, remainder="drop", sparse_threshold=0.)
    return ct.fit_transform(rows), ct


def predict_matrix(rows, cols, ct):
    return rows[cols].to_numpy(float) if ct is None else ct.transform(rows)


@lru_cache(maxsize=1)
def yasar_pools():
    """The primary Yasar regressors and their teachers used two OpenMP threads."""
    pools = set()
    for fold in folds("Yasar"):
        for step in fold["inner_plans"]:
            pools.add(tuple(step["train_subjects"]))
            pools.update(tuple(t["fit_subjects"]) for t in step["teachers"])
    return pools


def select_grid(rows, spec, cols, params):
    """Select by participant MAE exclusively within the fitting pool."""
    n = rows.subject.nunique()
    if n == 1:
        # The deepest Thomas folds have a single training participant.
        return 0, None
    y = rows[spec["target"]].to_numpy(float)
    cv = GroupKFold(min(5, n))
    pred = np.empty((len(params), len(rows)))
    for train, valid in cv.split(rows, groups=rows.subject):
        X, ct = matrix(rows.iloc[train], spec, cols)
        X_val = predict_matrix(rows.iloc[valid], cols, ct)
        for k, config in enumerate(params):
            model = XGBRegressor(**config).fit(X, y[train], verbose=False)
            pred[k, valid] = model.predict(X_val)
    errors = pd.DataFrame(np.abs(pred - y).T)
    scores = errors.groupby(rows.subject.to_numpy()).mean().mean()
    best = int(scores.idxmin())
    return best, pred[best]


def fit_arm(df, spec, pool, action):
    """Refit the selected regressor with the native histogram thread count."""
    domain = spec["dataset"]
    outer = len(pool) == df.subject.nunique() - 1
    two_threads = (outer and domain != "Thomas") or (
        domain == "Yasar" and tuple(sorted(pool)) in yasar_pools()
    )
    threads = 2 if two_threads else 1
    params = [dict(p, random_state=spec["seed"], n_jobs=threads) for p in spec["grid"]]
    rows = df[df.subject.isin(pool)]
    cols = spec["features"][action]
    with threadpool_limits(limits=threads, user_api="openmp"):
        best, oof = select_grid(rows, spec, cols, params)
        X, ct = matrix(rows, spec, cols)
        model = XGBRegressor(**params[best]).fit(X, rows[spec["target"]].to_numpy(float))
        values = model.predict(predict_matrix(df, cols, ct)).astype(float)
    if oof is None:
        oof = values[rows.row_id]
    return values, oof, best


@lru_cache(maxsize=1)
def runtime():
    import xgboost

    packages = ("numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "xgboost",
                "joblib", "threadpoolctl")
    build = xgboost.build_info()
    library = Path(build.pop("libxgboost"))
    with library.open("rb") as f:
        binary = hashlib.file_digest(f, "sha256").hexdigest()
    return (platform.platform(), platform.processor(), platform.python_version(),
            tuple(version(k) for k in packages), sorted(build.items()), binary)


@lru_cache(maxsize=None)
def signature(domain, stage="Base"):
    """Separate caches by input data, numerical runtime and upstream code."""
    core = Path(__file__).parent
    if stage == "Base":
        path = ROOT / domain / "processed_data" / f"{domain}.parquet"
        key = hashlib.sha256(path.read_bytes())
        key.update(repr(runtime()).encode())
        files = [Path(__file__), ROOT / "data_provider.py"]
    else:
        parent, sources = {
            "Heads": ("Base", ["Core/Sensing.py", "Core/Calibration.py"]),
            "Library": ("Heads", ["Core/Library.py"]),
            "Combination": ("Library", ["Core/Combination.py", "Core/TCN.py"]),
            "Training": ("Combination", ["Core/Train.py", "Evaluation/Metrics.py"]),
            "Variance": ("Base", ["Evaluation/Acquisition.py"]),
        }[stage]
        key = hashlib.sha256(signature(domain, parent).encode())
        files = [core.parent / name for name in sources]
        if stage == "Combination":
            import torch

            device = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
            key.update(repr((torch.__version__, torch.version.cuda, device,
                             torch.backends.cudnn.version())).encode())
    for src in files:
        key.update(src.read_bytes().replace(b"\r\n", b"\n"))
    return key.hexdigest()[:16]


def train(domain, pool, return_grid=False):
    a, df, spec = data(domain)
    pool = tuple(sorted(pool))
    if not pool or len(pool) != len(set(pool)) or not set(pool) < set(a["subjects"]):
        raise ValueError("Expected a nonempty training subset with unique participants")
    folder = Path(os.getenv("FGASF_OUTPUT", "Results")) / "Base" / domain / signature(domain)
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(",".join(pool).encode()).hexdigest()[:20]
    path = folder / f"{key}.npz"
    if not path.exists():
        results = [fit_arm(df, spec, pool, action) for action in spec["acts"]]
        values, oof, best = zip(*results)
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            np.savez_compressed(f, subjects=pool, prediction=np.column_stack(values),
                                oof=np.column_stack(oof), grid=best)
        Path(f.name).replace(path)
    with np.load(path, allow_pickle=False) as cache:
        if tuple(cache["subjects"]) != pool:
            raise ValueError("Unexpected training subjects")
        if return_grid:
            return dict(zip(spec["acts"], cache["grid"].tolist()))
        return cache["prediction"], cache["oof"]


def base_values(domain, pool):
    values, _ = train(domain, pool)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite XGBoost predictions")
    return values


def training_predictions(domain, pool):
    """Outer priors use independently tuned inner models, deeper ones use grid OOF."""
    a, df, _ = data(domain)
    tr = df[df.subject.isin(pool)]
    p = np.full((len(df), len(a["action_names"])), np.nan)
    excluded = set(a["subjects"]) - set(pool)
    if len(excluded) == 1:
        job = next(f for f in folds(domain) if f["outer"] in excluded)
        for step in job["inner_plans"]:
            ids = df.loc[df.subject.isin(step["validation_subjects"]), "row_id"]
            p[ids] = base_values(domain, step["train_subjects"])[ids]
    else:
        p[tr.row_id] = train(domain, pool)[1]
    if not np.isfinite(p[tr.row_id]).all():
        raise ValueError("Incomplete training predictions")
    return tr, p
