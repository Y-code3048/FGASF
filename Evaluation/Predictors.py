"""Prediction models with the original probe-dependent acquisition policies."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from Dataset.data_provider import data
from Evaluation.Baselines import CATEGORIES, SEED


MODELS = (
    "Random Forest",
    "Ridge",
    "Transformer",
    "Transformer+Utility",
    "FMUA-Net",
    "XGBoost+CNN",
    "XGBoost+Attention",
    "SSL-XGBoost",
    "GNN-XGBoost",
    "MOMENT-XGBoost",
)


def split(rows):
    cv = GroupKFold(min(5, rows.subject.nunique()))
    for a, b in cv.split(rows, groups=rows.subject):
        yield rows.iloc[a], rows.iloc[b]


def prepare(spec, cols, scale=False):
    fields = list(cols)
    if spec["dataset"] != "Thomas":
        fields.append(spec["clock"])
    terms = [("numeric", StandardScaler() if scale else "passthrough", fields)]
    for name in CATEGORIES[spec["dataset"]]:
        terms.append((name, OneHotEncoder(handle_unknown="ignore", sparse_output=False), [name]))
    return ColumnTransformer(terms, sparse_threshold=0.0)


def regress(train, test, spec, method):
    ridge = method == "Ridge"
    if ridge:
        grid = [dict(alpha=alpha) for alpha in (0.01, 0.1, 1.0, 10.0, 100.0)]
    else:
        grid = [
            dict(
                n_estimators=300,
                max_depth=depth,
                min_samples_leaf=leaf,
                max_features=features,
                random_state=SEED,
                n_jobs=1,
            )
            for depth, leaf, features in product([None, 8, 16], [1, 3, 5], ["sqrt", 0.5])
        ]
    estimator = Ridge if ridge else RandomForestRegressor
    target = spec["target"]
    predictions = []
    for action in spec["acts"]:
        cols = spec["features"][action]
        scores = [[] for _ in grid]
        for a, b in split(train):
            prep = prepare(spec, cols, scale=ridge)
            x = prep.fit_transform(a)
            v = prep.transform(b)
            for k, params in enumerate(grid):
                model = estimator(**params).fit(x, a[target].to_numpy(float))
                err = np.abs(model.predict(v) - b[target].to_numpy(float))
                scores[k].extend(pd.Series(err).groupby(b.subject.to_numpy()).mean())
        best = np.argmin(np.mean(scores, axis=1))
        prep = prepare(spec, cols, scale=ridge)
        x = prep.fit_transform(train)
        v = prep.transform(test)
        model = estimator(**grid[best]).fit(x, train[target].to_numpy(float))
        predictions.append(model.predict(v))
    return np.column_stack(predictions)


def choose(pred, y, utility=None, probability=None):
    if probability is not None:
        return int(probability.argmax())
    if not np.isfinite(pred).all():
        return -1
    if utility is None:
        error = np.abs(y - pred)
        utility = error[0] - error[1:]
    else:
        utility = utility[1:]
    j = int(utility.argmax())
    return j + 1 if utility[j] > 0 else 0


def replay(test, spec, cycles, costs, method, estimates, utility=None, probability=None):
    """Score registered cycles and separately retain the complete endpoint trajectories."""
    name = spec["dataset"]
    participant = test.subject.iloc[0]
    ids = dict(zip(test.row_id, range(len(test)), strict=True))
    y = test[spec["target"]].to_numpy(float)
    clock = test[spec["clock"]].to_numpy(float)
    actions = spec["acts"]
    sw = name == "SWIFTIES"
    scheduled = {c["probe"]: c["futures"] for c in cycles}
    chosen = np.zeros(len(test), dtype=int)
    decisions = {}
    for _, rows in test.groupby(spec["task"], sort=False):
        last, action = -np.inf, 0
        for row in rows.sort_values(spec["clock"]).row_id:
            i = ids[row]
            t = clock[i]
            if sw:
                probe = row in scheduled
            elif name == "Yasar":
                probe = t >= 40 and (t - 40) % 30 == 0
                if 0 < t - last <= 20:
                    chosen[i] = action
            else:
                probe = t % 3 == 0
                if not probe and 0 < t - last <= 2:
                    chosen[i] = action
            if probe:
                action = choose(
                    estimates[i],
                    y[i],
                    None if utility is None else utility[i],
                    None if probability is None else probability[i],
                )
                decisions[row] = action
                last = t
                if sw:
                    for future in scheduled[row]:
                        if clock[ids[future]] <= t:
                            raise ValueError("Acquisition must precede the scored endpoint.")
                        chosen[ids[future]] = action

    pred = estimates[np.arange(len(test)), chosen].copy()
    pred[chosen < 0] = np.nan
    key = dict(dataset=name, subject=participant, method=method, seed=SEED)
    frame = pd.DataFrame(
        dict(
            **key,
            task=test[spec["task"]].to_numpy(),
            row_id=test.row_id.to_numpy(),
            clock=clock,
            target=y,
            prediction=pred,
            action=[actions[j] if j >= 0 else "Unavailable" for j in chosen],
        )
    )
    frame[actions] = estimates.astype(float)
    frame["prediction"] = frame.prediction.astype(float)
    if not cycles:
        return None, frame
    errors, loads = [], []
    for c in cycles:
        p = c["probe"]
        j = decisions[p]
        load = costs[j] if j >= 0 else np.nan
        future = [ids[r] for r in c["futures"]]
        if any(chosen[i] != j for i in future):
            raise ValueError("Choice changed inside a committed interval.")
        loss = [] if sw else [abs(y[ids[p]] - estimates[ids[p], 0])]
        loss.extend(abs(y[future] - pred[future]))
        errors.extend(loss)
        loads.append(load)
    if method == "MOMENT-XGBoost" and name == "Thomas":
        # Partial raw support is usable for trajectories only.
        return None, frame
    if not np.isfinite(errors).all():
        raise ValueError("Incomplete prediction support for the registered cycles.")
    return dict(
        **key, MAE=np.mean(errors), RMSE=np.sqrt(np.mean(np.square(errors))), Load=np.mean(loads)
    ), frame


def predictors(name, methods=None, subjects=None, output=None):
    a, frame, spec = data(name)
    methods = list(MODELS if methods is None else methods)
    if set(methods) - set(MODELS):
        raise ValueError(f"Unknown models: {set(methods) - set(MODELS)}")
    if name == "Thomas" and "SSL-XGBoost" in methods:
        methods.remove("SSL-XGBoost")
    subjects = a["subjects"] if subjects is None else list(subjects)
    if set(subjects) - set(a["subjects"]):
        raise ValueError("Unknown participant.")
    rows, trajectories = [], []
    with threadpool_limits(limits=1):
        for subject in subjects:
            train = frame[frame.subject.ne(subject)]
            test = frame[frame.subject.eq(subject)]
            cycles = [c for c in a["reg"] if c["subject"] == subject]
            neural = None
            for method in methods:
                utility = probability = None
                if method in MODELS[:2]:
                    estimates = regress(train, test, spec, method)
                elif method in MODELS[2:5]:
                    from Evaluation.Transformer import transformer

                    if neural is None:
                        heads = bool(set(methods) & set(MODELS[3:5]))
                        neural = transformer(train, test, spec, a["reg"], heads)
                    estimates, values, gate = neural
                    if method == "Transformer+Utility":
                        utility = values
                    if method == "FMUA-Net":
                        probability = gate
                else:
                    from Evaluation.Fusion import fusion

                    estimates = fusion(train, test, spec, method)
                result, points = replay(
                    test, spec, cycles, a["costs"], method, estimates, utility, probability
                )
                if result is not None:
                    rows.append(result)
                trajectories.append(points)
    if output is not None and trajectories:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        pd.concat(trajectories, ignore_index=True).to_csv(
            folder / f"{name}_predictors.csv", index=False
        )
    return pd.DataFrame(rows)
