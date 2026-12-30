"""Ablations and acquisition policies under the native evaluation clocks."""

from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from Core.Calibration import fit_pooled, update
from Core.Model import base_values
from Core.Sensing import fit_data, prior, replay, select_action
from Dataset.data_provider import data
from Evaluation.Metrics import evaluate, holm, interval, summary

SEED = 20260817


def cohort(name):
    """Gather only held-out rows from each fitted participant fold."""
    a, df, s = data(name)
    subjects = a["subjects"].tolist()
    base = np.empty((len(df), len(s["acts"])))
    controls = defaultdict(dict)
    heads = []
    for subject in subjects:
        pool = tuple(p for p in subjects if p != subject)
        rows, teacher = fit_data(name, pool)
        adapter = prior(name, pool)[0][0]
        if subject in adapter.fit_subjects or subject in set(rows.subject):
            raise ValueError("Outer participant in prior")
        idx = df.loc[df.subject == subject, "row_id"].to_numpy()
        base[idx] = base_values(name, pool)[idx]
        heads.append(adapter.initialization)
        if len(heads) == 1:
            design = np.empty((len(df), *heads[0].shape))
        design[idx] = adapter.design(df.iloc[idx], base[idx])
        p = teacher[rows.row_id]
        x = adapter.design(rows, p)
        r = rows[s["target"]].to_numpy(float)[:, None] - p[:, 1:]
        # The stage-wise ablation pools rows. The calibration comparison
        # assigns equal total weight to each training participant.
        controls["Pooled"][subject] = np.stack(
            [
                np.linalg.solve(z.T @ z + 0.01 * len(r) * np.eye(z.shape[1]), z.T @ v)
                for z, v in zip(x.transpose(1, 0, 2), r.T)
            ]
        )
        if name == "Yasar":
            for kind in ("Linear", "MLP"):
                controls[kind][subject] = fit_pooled(rows, x, r, seed=SEED, mlp=kind == "MLP")
    return dict(a, base=base, design=design, priors=np.stack(heads)), controls


def cycle_errors(a, p):
    """Each action has a counterfactual score used only after committing the policy."""
    ids = np.asarray([c["futures"] for c in a["reg"]])
    probes = np.array([c["probe"] for c in a["reg"]])
    errors = a["target"][ids, None] - p[ids]
    probe = abs(a["target"][probes] - a["base"][probes, 0])[:, None]
    include = int(a["domain"] != "SWIFTIES")
    width = ids.shape[1] + include
    return (
        (abs(errors).sum(1) + include * probe) / width,
        ((errors**2).sum(1) + include * probe**2) / width,
        abs(errors).mean(1),
    )


def subject_order(a):
    name = a["domain"]
    subjects = {c["subject"] for c in a["reg"]}
    if name == "Yasar":
        return sorted(subjects, key=lambda s: int(s.split("_")[-1]))
    if name == "SWIFTIES":
        return sorted(subjects, key=lambda s: int(s[3:]))
    return sorted(subjects)


def matched(a, errors, actions):
    """Randomly reassign the same multiset of actions within each participant."""
    subjects = np.array([c["subject"] for c in a["reg"]])
    idx = [np.flatnonzero(subjects == s) for s in subject_order(a)]
    repeats = np.empty((1000, len(idx)))
    for i in range(len(repeats)):
        rng = np.random.default_rng(SEED + i)
        for j, k in enumerate(idx):
            shuffled = rng.permutation(actions[k])
            repeats[i, j] = errors[k, shuffled].mean()
    return repeats.mean(0)


def score(a, method, values, actions, control=False):
    actions = np.asarray(actions, int)
    mae, mse, future = cycle_errors(a, values)
    idx = np.arange(len(actions)), actions
    rows = pd.DataFrame(
        dict(
            subject=[c["subject"] for c in a["reg"]],
            MAE=mae[idx],
            MSE=mse[idx],
            future_MAE=future[idx],
            Load=a["costs"][actions],
        )
    )
    s = rows.groupby("subject").mean().loc[subject_order(a)]
    s["RMSE"] = np.sqrt(s.pop("MSE"))
    s = s.reset_index().assign(dataset=a["domain"], seed=SEED, method=method)
    if control:
        s["Random"] = matched(a, mae, actions)
        s["Gain"] = s.Random - s.MAE
    return s


def ablation(a, controls, output, source=None):
    name = a["domain"]
    actions = replay(a, kind="Original")["actions"]
    context = np.zeros_like(actions)
    full = np.full_like(actions, len(a["action_names"]) - 1)
    meta = replay(a)
    if not np.array_equal(actions, meta["actions"]):
        raise ValueError("The primary predictor must preserve sensing decisions")
    no_update = replay(a, freeze_head=True, policy="Calibrated")
    calibrated = replay(a, policy="Calibrated")
    scores = []

    def record(table, method, p, choice):
        scores.append(score(a, method, p, choice).assign(table=table))

    if name == "Yasar":
        record("Calibration", "Utility baseline", a["base"], actions)
        for kind, label in [
            ("Mean", "Mean residual"),
            ("Linear", "Pooled linear"),
            ("MLP", "Pooled MLP"),
        ]:
            result = replay(a, kind=kind, initializations=controls.get(kind))
            record("Calibration", label, result["prediction"], actions)
        record("Calibration", "Meta-XGB", meta["prediction"], actions)
        for i, act in enumerate(a["action_names"]):
            fixed = np.full_like(actions, i)
            record("Original", act, a["base"], fixed)
            record("Calibrated", act, meta["prediction"], fixed)
    record("Feedback", "No feedback", a["base"], context)
    record("Feedback", "No update", no_update["prediction"], no_update["actions"])
    record("Feedback", "No calibration", a["base"], actions)
    record("Feedback", "Calibrated", calibrated["prediction"], calibrated["actions"])
    zero = replay(a, priors=np.zeros_like(a["priors"]), policy="Calibrated")
    record("Controls", "Zero prior", zero["prediction"], zero["actions"])
    if name == "Yasar":
        record("Controls", "No utility", meta["prediction"], context)
    record("Stages", "S1", a["base"], context)
    record("Stages", "S2", a["base"], full)
    record("Stages", "S3", a["base"], actions)
    for label, frozen in [("S4", True), ("S5", False)]:
        result = replay(a, initializations=controls["Pooled"], freeze_head=frozen)
        record("Stages", label, result["prediction"], actions)
    record("Stages", "S6", meta["prediction"], actions)
    f = pd.read_csv((source or output) / name / "Predictions.csv", float_precision="round_trip")
    f = f[f.seed == SEED].copy()
    committed = {c["cycle_id"]: int(j) for c, j in zip(a["reg"], actions)}
    np.testing.assert_array_equal(f.action, f.cycle_id.map(committed))
    np.testing.assert_allclose(
        meta["prediction"][f.endpoint_id, f.action], f.Original_Meta, rtol=0, atol=1e-10
    )
    for field, label in [("S7", "S7"), ("FGASF", "S8")]:
        scores.append(evaluate(f, field, name, a["costs"]).assign(method=label, table="Stages"))
    participants = pd.concat(scores, ignore_index=True)
    participants.to_csv(output / name / "Ablation.csv", index=False)
    summary_frame = pd.concat(
        [
            summary(frame).assign(table=table)
            for table, frame in participants.groupby("table", sort=False)
        ],
        ignore_index=True,
    )
    summary_frame.to_csv(output / name / "Averages.csv", index=False)
    return participants


def budgets(a, output):
    rows = []
    detail = []
    for cap in [1.0, 0.75, 0.5, 1 / 3]:
        for method, kind, policy in [
            ("Utility baseline", "Original", "Utility"),
            ("Calibrated acquisition", "Meta", "Calibrated"),
        ]:
            result = replay(a, kind=kind, policy=policy, budget=cap)
            s = score(a, method, result["prediction"], result["actions"], True)
            detail.append(s.assign(cap=cap))
            dif = s.Gain.to_numpy()
            low, high = interval(dif)
            nz = dif[abs(dif) > 1e-12]
            rows.append(
                dict(
                    dataset=a["domain"],
                    cap=cap,
                    method=method,
                    MAE=s.MAE.mean(),
                    Load=s.Load.mean(),
                    Random=s.Random.mean(),
                    Gain=s.Gain.mean(),
                    low=low,
                    high=high,
                    p=wilcoxon(nz).pvalue if len(nz) else np.nan,
                )
            )
    result = pd.DataFrame(rows)
    valid = result.p.notna()
    result.loc[valid, "Holm"] = holm(result.p[valid])
    result["Retention"] = 100 * result.groupby("method").MAE.transform("first") / result.MAE
    result.to_csv(output / a["domain"] / "Budget.csv", index=False)
    parts = pd.concat(detail, ignore_index=True)
    parts.to_csv(output / a["domain"] / "Random.csv", index=False)
    return parts


def trajectories(a, output):
    """Descriptive endpoint population, including tails outside complete Yasar cycles."""
    name = a["domain"]
    base = a["base"]
    records = []
    for si, subject in enumerate(a["subjects"]):
        mask = a["subject_index"] == si
        for task in sorted(set(a["tasks"][mask])):
            idx = np.flatnonzero(mask & (a["tasks"] == task))
            theta = a["priors"][si].copy()
            support = []
            action = 0
            last = None
            events = {
                c["probe"]: c["futures"]
                for c in a["reg"]
                if c["subject"] == subject and c["task"] == task
            }
            assigned = {}
            for rid in idx[np.argsort(a["clock"][idx], kind="stable")]:
                t = a["clock"][rid]
                probe = rid in events
                if name == "Thomas":
                    probe = t % 3 == 0
                    role = last if last is not None and 0 < t - a["clock"][last] <= 2 else None
                    full = len(a["action_names"]) - 1 if role is not None else 0
                    act = action if role is not None else 0
                elif name == "Yasar":
                    probe = t >= 40 and (t - 40) % 30 == 0
                    role = last if last is not None and 0 < t - a["clock"][last] <= 20 else None
                    full = len(a["action_names"]) - 1 if not probe else 0
                    act = action if role is not None else 0
                else:
                    role, act = assigned.get(rid, (None, 0))
                    full = len(a["action_names"]) - 1 if role is not None else 0
                corrected = base[rid, act]
                if act:
                    corrected += np.clip(a["design"][rid, act - 1] @ theta[act - 1], -2, 2)
                for label, col, p in [
                    ("Context", 0, base[rid, 0]),
                    ("Fixed full sensing", full, base[rid, full]),
                    ("Utility baseline", act, base[rid, act]),
                    ("Meta-XGB", act, corrected),
                ]:
                    records.append(
                        (
                            name,
                            label,
                            subject,
                            task,
                            rid,
                            t,
                            a["target"][rid],
                            p,
                            a["action_names"][col],
                            role,
                        )
                    )
                if probe:
                    last = rid
                    action = select_action(a["target"][rid], base[rid], a["costs"])
                    for q in events.get(rid, []):
                        assigned[q] = (rid, action)
                    support = (support + [rid])[-3:]
                    start = theta if name == "Yasar" else a["priors"][si]
                    theta = update(
                        start, a["design"][support], a["target"][support, None] - base[support, 1:]
                    )
    df = pd.DataFrame(
        records,
        columns="dataset method subject task row_id clock target prediction action probe".split(),
    )
    df.to_csv(output / f"{name}_replay.csv", index=False)
    return df
