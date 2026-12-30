"""Full-sensing comparators with participant-disjoint model selection."""

from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier, XGBRegressor


SEED = 20260817
METHODS = (
    "Threshold XGB",
    "SVR",
    "Prototype adapter",
    "DANN+SupCon",
    "Reconstruction TTA",
    "Ridge adapter",
    "RF-XGB adapter",
    "FatigueNet adapter",
    "Equal-weight XGB",
)
SINGLE = {"Prototype adapter", "DANN+SupCon", "Reconstruction TTA"}
FEEDBACK = {"SVR", "Ridge adapter", "RF-XGB adapter"}
SCALES = {"Yasar": (6, 20), "SWIFTIES": (6, 20), "Thomas": (1, 10)}
BANDS = {"Yasar": 5, "SWIFTIES": 6, "Thomas": 4}
CATEGORIES = {
    "Yasar": ["task_id", "load_range"],
    "SWIFTIES": ["joint", "static_dynamic"],
    "Thomas": [],
}


def history(data, spec, cycles):
    """Deliver only earlier probes from the same participant and task."""
    name = spec["dataset"]
    arm = "EIP" if name == "Yasar" else "EI"
    columns = spec["features"][arm] + spec["features"]["C"]
    if name != "Thomas":
        columns = columns + [spec["clock"]] + CATEGORIES[name]
    x = data[list(dict.fromkeys(columns))].copy()
    clock = data[spec["clock"]].to_numpy()
    target = data[spec["target"]].to_numpy()
    support = {}
    for c in cycles:
        key = c["subject"], c["task"]
        support.setdefault(key, set()).add(c["probe"])
    values = np.full((len(data), 6), np.nan)
    for key, task in data.groupby(["subject", spec["task"]], sort=True):
        probes = sorted(support.get(key, []), key=lambda i: (clock[i], i))
        for i in task.row_id:
            before = [j for j in probes if clock[j] < clock[i]]
            last = before[-3:]
            if last:
                y = target[last]
                change = y[-1] - y[-2] if len(y) > 1 else 0.0
                values[i] = y[-1], y.mean(), change, clock[i] - clock[last[-1]], len(before), 0.0
            else:
                values[i, 4:] = 0.0, 1.0
    fields = ["latest", "mean_last3", "change_last2", "age", "total_count", "missing"]
    for j, field in enumerate(fields):
        x["delivered_" + field] = values[:, j]
    return x


def features(x, categorical):
    numeric = [k for k in x if k not in categorical]
    impute = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    encode = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        [("numeric", impute, numeric), ("categorical", encode, categorical)], sparse_threshold=0.0
    )


def inputs(data, spec, train, test):
    name = spec["dataset"]
    arm = "EIP" if name == "Yasar" else "EI"
    terms = [("signal", "passthrough", spec["features"][arm])]
    if name != "Thomas":
        terms.append(("time", "passthrough", [spec["clock"]]))
        encode = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        terms.append(("context", encode, CATEGORIES[name]))
    prep = ColumnTransformer(terms, sparse_threshold=0.0)
    return prep.fit_transform(data.iloc[train]), prep.transform(data.iloc[test])


def role_weights(name, cycles, pool, n):
    # The probe error is constant across all candidate hyperparameters.
    counts = Counter(c["subject"] for c in cycles if c["subject"] in pool)
    weights = np.zeros(n)
    for c in cycles:
        subject = c["subject"]
        if subject not in counts:
            continue
        size = len(c["futures"]) + (name != "SWIFTIES")
        for i in c["futures"]:
            weights[i] += 1 / size / counts[subject] / len(counts)
    return weights


def participant_mae(y, pred, subjects):
    errors = pd.DataFrame({"subject": np.asarray(subjects), "error": np.abs(np.asarray(y) - pred)})
    return errors.groupby("subject").error.mean().mean()


def select(scores):
    best = 0
    for k in range(1, len(scores)):
        if scores[k] < scores[best] - 1e-10:
            best = k
    return best


def ordinal(x, y, v, scale, params, seed):
    """Sum independent exceedance probabilities on the native RPE scale."""
    if not np.array_equal(y, np.rint(y)) or y.min() < scale[0] or y.max() > scale[1]:
        raise ValueError("Threshold XGB requires integer labels in the native range.")
    pred = np.full(len(v), scale[0], float)
    for threshold in range(*scale):
        binary = (y > threshold).astype(int)
        if np.unique(binary).size == 1:
            pred += int(binary[0])
        else:
            opts = dict(
                params,
                objective="binary:logistic",
                n_jobs=1,
                random_state=seed,
                eval_metric="logloss",
            )
            model = XGBClassifier(**opts).fit(x, binary)
            pred += model.predict_proba(v)[:, 1]
    return pred


def predict(method, x, y, v, params, seed, name):
    if method == "Threshold XGB":
        return ordinal(x, y, v, SCALES[name], params, seed)
    if method == "SVR":
        cost, gamma, eps = params
        model = SVR(
            C=cost,
            gamma=gamma,
            epsilon=eps,
            kernel="rbf",
            tol=1e-5,
            max_iter=100000,
            cache_size=256,
        ).fit(x, y)
        if model.fit_status_:
            raise FloatingPointError("SVR did not converge.")
    elif method == "Ridge adapter":
        components, keep, alpha = params
        model = make_pipeline(
            features(x, CATEGORIES[name]),
            MinMaxScaler(),
            PCA(n_components=components, svd_solver="full"),
            RFE(Ridge(alpha=1.0), n_features_to_select=keep, step=1),
            Ridge(alpha=alpha),
        ).fit(x, y)
    else:
        model = XGBRegressor(**dict(params, n_jobs=1, random_state=seed)).fit(x, y)
    return model.predict(v)


def transform(method, data, spec, shared, train, test, seed):
    name = spec["dataset"]
    y = data[spec["target"]].to_numpy(float)[train]
    if method == "Threshold XGB":
        return inputs(data, spec, train, test)
    if method in FEEDBACK:
        if method == "Ridge adapter":
            return shared.iloc[train], shared.iloc[test]
        prep = make_pipeline(features(shared, CATEGORIES[name]), StandardScaler())
        x = prep.fit_transform(shared.iloc[train])
        v = prep.transform(shared.iloc[test])
        if method == "RF-XGB adapter":
            rf = RandomForestRegressor(
                n_estimators=200, max_features=1.0, random_state=SEED, n_jobs=1
            ).fit(x, y)
            top = np.argsort(-rf.feature_importances_, kind="stable")[:100]
            x, v = x[:, top], v[:, top]
        return x, v
    if method == "Reconstruction TTA":
        from Evaluation.Networks import reconstruct

        return reconstruct(data.iloc[train], data.iloc[test], spec, seed)
    arm = "EIP" if name == "Yasar" else "EI"
    fields = spec["features"]
    cols = [k for k in fields[arm] if k not in fields["C"]]
    signals = data[cols].to_numpy(float)
    prep = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    x = prep.fit_transform(signals[train])
    v = prep.transform(signals[test])
    if method == "FatigueNet adapter":
        from Evaluation.Networks import fatigue_net

        groups = [[cols.index(k) for k in fields[a] if k in cols] for a in "EIP" if a in fields]
        return fatigue_net(x, y, v, groups, seed)
    return x, v


def fit(method, data, spec, cycles, shared, train, test, seeds):
    name = spec["dataset"]
    groups = data.subject.to_numpy()
    pool = sorted(set(groups[train]))
    y = data[spec["target"]].to_numpy(float)
    cv = GroupKFold(min(5, len(pool)))
    folds = [(train[a], train[b]) for a, b in cv.split(train, groups=groups[train])]
    if method == "Prototype adapter":
        return {SEED: prototype(data, spec, cycles, folds, train, test)}
    grid = spec["grid"]
    if method == "SVR":
        grid = list(product([1.0, 10.0, 100.0], ["scale", 0.01], [0.5, 0.1]))
    elif method == "Ridge adapter":
        grid = list(product([15, 20], [10, 15], [0.1, 0.01]))
    if method == "DANN+SupCon":
        from Evaluation.Networks import adversarial

        inner, outer = adversarial(data, spec, folds, train, test, SEED)
    else:
        inner = (transform(method, data, spec, shared, a, b, SEED) for a, b in folds)
    oof = np.full((len(grid), len(data)), np.nan)
    for (a, b), (x, v) in zip(folds, inner, strict=True):
        for k, params in enumerate(grid):
            oof[k, b] = predict(method, x, y[a], v, params, SEED, name)
    if not np.isfinite(oof[:, train]).all():
        raise ValueError("Incomplete inner predictions.")
    if method in {"Threshold XGB", "Reconstruction TTA", "DANN+SupCon"}:
        best = select([participant_mae(y[train], p[train], groups[train]) for p in oof])
    else:
        w = role_weights(name, cycles, pool, len(data))
        mask = w > 0
        scores = np.abs(oof[:, mask] - y[mask]) @ w[mask]
        best = next(k for k, score in enumerate(scores) if score <= min(scores) + 1e-10)
    predictions = {}
    for seed in seeds:
        if method in {"SVR", "Ridge adapter"} and predictions:
            predictions[seed] = next(iter(predictions.values()))
            continue
        if method == "DANN+SupCon":
            x, v = outer
        else:
            x, v = transform(method, data, spec, shared, train, test, seed)
        predictions[seed] = predict(method, x, y[train], v, grid[best], seed, name)
    return predictions


def prototypes(data, spec, cycles, train, test):
    """Blend band centroids with the most recent task-local probe vectors."""
    name = spec["dataset"]
    bins = BANDS[name]
    edges = np.linspace(*SCALES[name], bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    y = data[spec["target"]].to_numpy(float)
    x, v = inputs(data, spec, train, test)
    scaler = StandardScaler()
    x, v = scaler.fit_transform(x), scaler.transform(v)
    bands = np.minimum(np.searchsorted(edges, y[train], side="right") - 1, bins - 1)
    valid = np.unique(bands)
    centroid = np.zeros((bins, x.shape[1]))
    for b in valid:
        centroid[b] = x[bands == b].mean(axis=0)
    probes = {c["probe"] for c in cycles}
    vectors = dict(zip(test, v, strict=True))
    values = {}
    view = data.iloc[test]
    for _, task in view.groupby(["subject", spec["task"]], sort=True):
        buffer = []
        for _, block in task.groupby(spec["clock"], sort=True):
            proto = centroid.copy()
            for b in valid:
                history = [z for band, z in buffer if band == b]
                if history:
                    proto[b] = 0.7 * centroid[b] + 0.3 * np.mean(history, axis=0)
            pending = []
            for i in block.row_id:
                z = vectors[i]
                logits = -np.linalg.norm(proto[valid] - z, axis=1)
                weights = np.exp(logits - logits.max())
                weights /= weights.sum()
                values[i] = float(weights @ centers[valid])
                if i in probes:
                    band = min(np.searchsorted(edges, y[i], side="right") - 1, bins - 1)
                    pending.append((band, z))
            buffer = (buffer + pending)[-3:]
    return np.array([values[i] for i in test])


def prototype(data, spec, cycles, folds, train, test):
    from Core.Model import fit_arm

    name = spec["dataset"]
    arm = "EIP" if name == "Yasar" else "EI"
    pool = sorted(set(data.subject.iloc[train]))
    weights = role_weights(name, cycles, pool, len(data))
    candidates = [0.8, 0.7, 0.6, 0.5]
    y = data[spec["target"]].to_numpy(float)
    scores = np.zeros(len(candidates))
    for a, b in folds:
        fit = sorted(set(data.subject.iloc[a]))
        base = fit_arm(data, spec, fit, arm)[0][b]
        pred = prototypes(data, spec, cycles, a, b)
        for k, w in enumerate(candidates):
            # The context error is additive and shared by all mixing weights.
            scores[k] += np.abs(w * base + (1 - w) * pred - y[b]) @ weights[b]
    w = candidates[select(scores)]
    base = fit_arm(data, spec, pool, arm)[0][test]
    pred = prototypes(data, spec, cycles, train, test)
    return w * base + (1 - w) * pred


def benchmark(
    name,
    data,
    spec,
    cycles,
    probe,
    methods=None,
    subjects=None,
    seeds=(SEED, 111, 222),
    output=None,
):
    """Train each model on the outer pool and score eligible roles by participant.

    The common context prediction at each probe uses the primary seed throughout.
    The prototype, adversarial and reconstruction adapters use one training seed.
    """
    spec = dict(spec, dataset=name)
    methods = METHODS if methods is None else tuple(methods)
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown comparators: {unknown}")
    if not np.array_equal(data.row_id, np.arange(len(data))):
        raise ValueError("Input row order differs from the event indices.")
    if isinstance(probe, dict):
        probe = probe[SEED]
    probe = np.asarray(probe)
    y = data[spec["target"]].to_numpy(float)
    clock = data[spec["clock"]].to_numpy()
    eligible = sorted({c["subject"] for c in cycles})
    subjects = eligible if subjects is None else list(subjects)
    if set(subjects) - set(eligible):
        raise ValueError("Participant has no eligible evaluation cycles.")
    shared = history(data, spec, cycles) if set(methods) & FEEDBACK else None
    rows, endpoints = [], []
    with threadpool_limits(limits=1):
        for subject in subjects:
            train = np.flatnonzero(data.subject.ne(subject))
            test = np.flatnonzero(data.subject.eq(subject))
            held_out = [c for c in cycles if c["subject"] == subject]
            for method in methods:
                runs = [SEED] if method in SINGLE else seeds
                values = fit(method, data, spec, cycles, shared, train, test, runs)
                for seed, pred in values.items():
                    key = dict(dataset=name, method=method, subject=subject, seed=seed, Load=1.0)
                    lookup = dict(zip(test, pred, strict=True))
                    errors, losses = [], []
                    for c in held_out:
                        p = c["probe"]
                        if data.subject.iloc[p] != subject:
                            raise ValueError("Probe and evaluation participant do not match.")
                        cost = abs(float(probe[p]) - y[p])
                        loss = [] if name == "SWIFTIES" else [cost]
                        for i in c["futures"]:
                            loss.append(abs(float(lookup[i]) - y[i]))
                            endpoints.append(
                                dict(
                                    **key,
                                    task=c["task"],
                                    cycle_id=c["cycle_id"],
                                    endpoint_id=i,
                                    probe=p,
                                    target=y[i],
                                    prediction=float(lookup[i]),
                                    probe_error=cost,
                                    clock=clock[i],
                                )
                            )
                        errors.extend(loss)
                        losses.append(np.mean(loss))
                    if not np.isfinite(errors).all():
                        raise ValueError("Missing predictions in a scored cycle.")
                    rows.append(
                        dict(**key, MAE=np.mean(losses), RMSE=np.sqrt(np.mean(np.square(errors))))
                    )
    if output is not None:
        path = Path(output)
        path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(endpoints).to_csv(path / f"{name}_benchmark.csv", index=False)
    return pd.DataFrame(rows)


def feedback(name, subjects=None, output=None):
    """Compare context alone with context plus six delivered-report features.

    Only the history model tunes XGBoost. The restricted fit inherits its
    parameters but refits all preprocessing and importance rankings.
    """
    from Dataset.data_provider import data

    a, frame, spec = data(name)
    cycles = a["reg"]
    y = a["target"]
    context = list(spec["features"]["C"])
    if name != "Thomas":
        context = [spec["clock"], *CATEGORIES[name]]
    x = history(frame, spec, cycles)
    columns = context + [c for c in x if c.startswith("delivered_")]
    eligible = sorted({c["subject"] for c in cycles})
    subjects = eligible if subjects is None else list(subjects)
    if set(subjects) - set(eligible):
        raise ValueError("Participant has no registered evaluation cycles.")
    method = "RF-XGB adapter"
    rows = []
    with threadpool_limits(limits=1):
        for subject in subjects:
            pool = sorted(set(frame.subject) - {subject})
            train = np.flatnonzero(frame.subject.ne(subject))
            test = np.array([i for c in cycles if c["subject"] == subject for i in c["futures"]])
            w = role_weights(name, cycles, pool, len(frame))
            mask = w > 0
            oof = np.full((len(spec["grid"]), len(frame)), np.nan)
            splits = GroupKFold(min(5, len(pool)))
            for ti, vi in splits.split(train, groups=frame.subject.iloc[train]):
                tr, va = train[ti], train[vi]
                xx, v = transform(method, frame, spec, x[columns], tr, va, SEED)
                for k, param in enumerate(spec["grid"]):
                    oof[k, va] = predict(method, xx, y[tr], v, param, SEED, name)
            scores = np.abs(oof[:, mask] - y[mask]) @ w[mask]
            best = next(k for k, score in enumerate(scores) if score <= min(scores) + 1e-10)
            params = spec["grid"][best]
            pairs = [
                transform(method, frame, spec, x[fields], train, test, SEED)
                for fields in [context, columns]
            ]
            for seed in (SEED, 111, 222):
                mae = []
                for xx, v in pairs:
                    p = predict(method, xx, y[train], v, params, seed, name)
                    mae.append(float(np.abs(p - y[test]).mean()))
                rows.append(
                    dict(dataset=name, subject=subject, seed=seed, context=mae[0], history=mae[1])
                )
    result = pd.DataFrame(rows)
    if output is not None:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        result.to_csv(folder / f"{name}_feedback.csv", index=False)
    return result
