"""Native endpoint tables, full-probe cycles and participant splits."""
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
DATASETS = {
    # (task, clock, report, physiological group weights)
    "Yasar": ("task_id", "borg_time_s", "Borg", (30, 18, 1)),
    "SWIFTIES": ("task_id", "endpoint_s", "RPE", (5, 3)),
    "Thomas": ("ID", "rep_num", "RPE", (1, 1)),
}


def grid(domain):
    thomas = domain == "Thomas"
    depths, rates = ((2, 3), (.03, .08)) if thomas else ((3, 5), (.05, .1))
    return [
        dict(max_depth=d, learning_rate=lr, min_child_weight=w,
             n_estimators=250 if thomas else 300, subsample=.8,
             colsample_bytree=.8 if thomas else .7, reg_lambda=1.,
             objective="reg:squarederror", tree_method="hist",
             n_jobs=2 if domain == "Yasar" else 1,
             **({"reg_alpha": 0.} if thomas else {}))
        for d, lr, w in product(depths, rates, (1, 5))
    ]


def features(domain, columns):
    # Preserve the feature order within each physiological group.
    emg = [c for c in columns if c.startswith("emg_")]
    if domain == "Thomas":
        context = ["weight_kg", "set_index_within_load", "rep_num"]
        imu = [c for c in columns if c.startswith(("rep_", "up_", "down_", "acc_", "jerk_", "gyro_"))
               and c != "rep_num"]
    else:
        context = []  # Elapsed time and categorical context are encoded per split.
        imu = [c for c in columns if c.startswith("imu__")]
    groups = dict(C=context, E=context + emg, I=context + imu, EI=context + emg + imu)
    if domain == "Yasar":
        groups["P"] = [c for c in columns if c.startswith("ppg__")]
        groups["EIP"] = groups["EI"] + groups["P"]
    return groups


def cycles(df, domain, task, clock):
    """Use the native clock. Incomplete tails do not enter the cycle scores."""
    records = []
    for (subject, name), rows in df.groupby(["subject", task], sort=False):
        times = dict(zip(rows[clock], rows.row_id))
        for t, probe in times.items():
            if domain == "Yasar":
                if t % 30 != 10 or t + 10 not in times or t + 20 not in times:
                    continue
                future = [times[t + 10], times[t + 20]]
                key = f"{subject}|{name}|{t - 10}"
            elif domain == "SWIFTIES":
                # A few intervals end one second before the nominal endpoint.
                end = times.get(t + 20, times.get(t + 19))
                if end is None:
                    continue
                future = [end]
                key = f"{subject}_{name}_c{int(t // 10):02d}"
            else:
                if t % 3 or t + 1 not in times or t + 2 not in times:
                    continue
                future = [times[t + 1], times[t + 2]]
                key = f"{subject}|{name}|{int(t)}"
            records.append(dict(cycle_id=key, subject=subject, task=name,
                                probe=probe, futures=future, probe_time=t))
    return records


@lru_cache(maxsize=3)
def data(domain):
    task, clock, target, weights = DATASETS[domain]
    df = pd.read_parquet(ROOT / domain / "processed_data" / f"{domain}.parquet")
    df["row_id"] = np.arange(len(df))
    if df.duplicated(["subject", task, clock]).any():
        raise ValueError(f"Duplicate endpoints in {domain}")
    subjects, indices = np.unique(df.subject.to_numpy(str), return_inverse=True)
    actions = ["C", "E", "I", "P", "EIP"] if domain == "Yasar" else ["C", "E", "I", "EI"]
    spec = dict(dataset=domain, features=features(domain, df.columns), acts=actions,
                target=target, clock=clock, task=task, grid=grid(domain), seed=20260817)
    # One full probe followed by two segments at the chosen acquisition rate.
    rates = np.array([0, *weights, sum(weights)]) / sum(weights)
    costs = 1 / 3 + (2 / 3) * rates if domain == "Yasar" else (1 + 2 * rates) / 3
    a = dict(domain=domain, subjects=subjects, subject_index=indices,
             target=df[target].to_numpy(float), tasks=df[task].to_numpy(str),
             clock=df[clock].to_numpy(float), action_names=np.array(actions),
             costs=costs, reg=cycles(df, domain, task, clock))
    return a, df, spec


def split(rows):
    groups = rows.subject
    cv = GroupKFold(min(5, groups.nunique()))
    for i, j in cv.split(rows, groups=groups):
        yield sorted(groups.iloc[i].unique()), sorted(groups.iloc[j].unique())


@lru_cache(maxsize=3)
def folds(domain):
    a, df, _ = data(domain)
    plans = []
    for outer in a["subjects"].tolist():
        inner = []
        for k, (train, valid) in enumerate(split(df[df.subject != outer])):
            teachers = [
                dict(partition=j, fit_subjects=fit, evaluation_subjects=test)
                for j, (fit, test) in enumerate(split(df[df.subject.isin(train)]))
            ]
            inner.append(dict(dataset=domain, outer=outer, inner_fold=k,
                              train_subjects=train, validation_subjects=valid,
                              forbidden_subjects=sorted([outer, *valid]), teachers=teachers))
        plans.append(dict(domain=domain, outer=outer, inner_plans=inner))
    return plans
