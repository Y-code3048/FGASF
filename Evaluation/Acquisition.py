"""Probe selection, training-only uncertainty tuning and hardware profiling."""

import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter, perf_counter_ns
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from Core.Calibration import fit_prior, update
from Core.Model import train, matrix, predict_matrix, base_values, signature
from Core.Sensing import replay, select_action, fit_data
from Dataset.data_provider import data, folds
from Evaluation.Ablation import score, cycle_errors, SEED


def variance(name, pool, output):
    """Variance across seed refits of the same training-selected grid."""
    a, d, s = data(name)
    key = ",".join(sorted(pool)).encode()

    root = Path(os.getenv("FGASF_OUTPUT", output))
    folder = root / name / "Variance" / signature(name, "Variance")
    path = folder / (sha256(key).hexdigest()[:24] + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return z["variance"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tr = d[d.subject.isin(pool)]
    valid = d[~d.subject.isin(pool)]
    idx = valid.row_id.to_numpy()
    grid = train(name, pool, return_grid=True)
    p = base_values(name, pool)
    var = np.zeros_like(p)
    threads = 2 if name == "Yasar" or (name == "SWIFTIES" and valid.subject.nunique() == 1) else 1
    with threadpool_limits(limits=threads, user_api="openmp"):
        for j, act in enumerate(s["acts"]):
            cols = s["features"][act]
            x, ct = matrix(tr, s, cols)
            xv = predict_matrix(valid, cols, ct)
            cfg = dict(s["grid"][grid[act]], n_jobs=threads)
            preds = [p[idx, j]]
            for seed in (111, 222, 333, 444):
                model = XGBRegressor(**cfg, random_state=seed).fit(
                    x, tr[s["target"]].to_numpy(float)
                )
                preds.append(model.predict(xv).astype(float))
            var[idx, j] = np.var(
                np.stack(preds, axis=0 if name == "Yasar" else 1),
                axis=0 if name == "Yasar" else 1,
                ddof=1,
            )
    np.savez_compressed(path, variance=var)
    return var


def uncertainty(a, output):
    name = a["domain"]
    subjects = a["subjects"].tolist()
    actions = np.full(len(a["reg"]), -1, int)
    factors = []
    for fold in folds(name):
        subject = fold["outer"]
        pool = tuple(s for s in subjects if s != subject)
        train_reg = [c for c in a["reg"] if c["subject"] != subject]
        probe = np.array([c["probe"] for c in train_reg])
        p, v = np.zeros_like(a["base"]), np.zeros_like(a["base"])
        for step in fold["inner_plans"]:
            rows = np.isin(a["subjects"][a["subject_index"]], step["validation_subjects"])
            sub = step["train_subjects"]
            p[rows] = base_values(name, sub)[rows]
            v[rows] = variance(name, sub, output)[rows]
        err = abs(a["target"][probe, None] - p[probe])
        loss = cycle_errors(dict(a, reg=train_reg, base=p), p)[0]
        labels = [c["subject"] for c in train_reg]
        risks = []
        for value in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0):
            selected = np.argmax(err[:, :1] - err + value * v[probe], 1)
            mae = pd.Series(loss[np.arange(len(probe)), selected]).groupby(labels).mean().mean()
            risks.append((mae, value))
        mae, value = min(risks)
        factors.append(dict(subject=subject, coefficient=value, training_MAE=mae))
        vv = variance(name, pool, output)
        for i, c in enumerate(a["reg"]):
            if c["subject"] == subject:
                j = c["probe"]
                errors = abs(a["target"][j] - a["base"][j])
                actions[i] = np.argmax(errors[0] - errors + value * vv[j])
    if np.any(actions < 0):
        raise ValueError("Missing uncertainty decisions")
    pd.DataFrame(factors).to_csv(output / name / "Uncertainty.csv", index=False)
    return actions


def strategies(a, output):
    meta = replay(a)
    fixed = np.full(len(a["reg"]), len(a["action_names"]) - 1)
    absolute = replay(a, kind="Original", policy="Absolute-error")["actions"]
    policies = {
        "Fixed full sensing": fixed,
        "Absolute error": absolute,
        "Uncertainty": uncertainty(a, output),
        "Utility": meta["actions"],
    }
    parts = pd.concat(
        [
            score(a, "Meta-XGB + " + key, meta["prediction"], actions)
            for key, actions in policies.items()
        ],
        ignore_index=True,
    )
    out = output / a["domain"]
    parts.to_csv(out / "Strategies.csv", index=False)
    pd.DataFrame(policies).assign(cycle_id=[c["cycle_id"] for c in a["reg"]]).to_csv(
        out / "Actions.csv", index=False
    )
    return parts


def measure(fn):
    for _ in range(5):
        fn()
    times = []
    for _ in range(30):
        t = perf_counter_ns()
        fn()
        times.append((perf_counter_ns() - t) / 1e6)
    return np.asarray(times)


def profile(a, output):
    """Selected-grid refit and latency on stored features, excluding I/O and tuning."""
    name = a["domain"]
    _, df, s = data(name)
    db = dict(name=name, features=s["features"], target_col=s["target"])
    records = []
    trials = []
    arms = s["acts"]
    threads = 1 if name == "Thomas" else 2
    for subject in a["subjects"]:
        pool = tuple(str(q) for q in a["subjects"] if q != subject)
        tr = df[df.subject != subject]
        te = df[df.subject == subject]
        one = te.iloc[:1]
        grid = train(name, pool, return_grid=True)
        models, transforms = [], []
        fit_time = 0.0
        with threadpool_limits(limits=threads, user_api="openmp"):
            for j, act in enumerate(arms):
                cols = s["features"][act]
                start = perf_counter()
                x, ct = matrix(tr, s, cols)
                xv = predict_matrix(te, cols, ct)
                cfg = dict(s["grid"][grid[act]], random_state=SEED, n_jobs=threads)
                model = XGBRegressor(**cfg).fit(x, tr[s["target"]].to_numpy(float), verbose=False)
                fit_time += perf_counter() - start
                np.testing.assert_allclose(
                    model.predict(xv), a["base"][te.row_id, j], atol=1e-12, rtol=0
                )
                models.append(model)
                transforms.append(ct)
            rows, teacher = fit_data(name, pool)
            teachers = teacher[rows.row_id]
            start = perf_counter()
            adapter, _, _ = fit_prior(db, rows, teachers, SEED)
            meta_time = perf_counter() - start
            theta = adapter.initialization

            def predict(j, correct=False):
                value = (
                    models[j]
                    .predict(predict_matrix(one, s["features"][arms[j]], transforms[j]))
                    .astype(float)
                )
                if correct and j:
                    z = (value - adapter.pred_mean[j - 1]) / adapter.pred_scale[j - 1]
                    design = np.column_stack([adapter.context(one), z])
                    value += np.clip(design @ theta[j - 1], -2, 2)
                return value[0]

            def choose(correct):
                pp = np.array([predict(j, correct) for j in range(len(arms))])
                return select_action(float(one[s["target"]].iloc[0]), pp, a["costs"])

            p = a["base"][one.row_id]
            x = adapter.design(one, p)
            residual = one[s["target"]].to_numpy(float)[:, None] - p[:, 1:]
            timings = {
                "base": measure(lambda: predict(len(arms) - 1)),
                "corrected": measure(lambda: predict(len(arms) - 1, True)),
                "probe": measure(lambda: choose(False)),
                "calibrated": measure(lambda: choose(True)),
                "update": measure(lambda: update(theta, x, residual)),
            }
        for op, values in timings.items():
            trials.extend(
                dict(subject=subject, operation=op, repeat=i, ms=v) for i, v in enumerate(values)
            )
        for method, endpoint, probe in [
            ("Utility baseline", "base", "probe"),
            ("Meta-XGB", "corrected", "probe"),
            ("Calibrated acquisition", "corrected", "calibrated"),
        ]:
            fit = meta_time if endpoint == "corrected" else 0.0
            records.append(
                dict(
                    subject=subject,
                    method=method,
                    base_s=fit_time,
                    adapter_s=fit,
                    total_s=fit_time + fit,
                    endpoint_ms=np.median(timings[endpoint]),
                    p95_ms=np.percentile(timings[endpoint], 95),
                    probe_ms=np.median(timings[probe]),
                    update_ms=np.median(timings["update"]) if fit else 0.0,
                )
            )
    pd.DataFrame(trials).to_csv(output / name / "Latency.csv", index=False)
    df = pd.DataFrame(records)
    df.to_csv(output / name / "Timing.csv", index=False)
    return df.groupby("method", sort=False).mean(numeric_only=True).reset_index()
