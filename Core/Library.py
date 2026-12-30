"""Out-of-fold prediction library for a fixed information set."""

import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog, minimize
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from Core.Model import signature
from Core.Sensing import concatenate, digest, get_bank, save
from Dataset.data_provider import folds


def checkpoint(folder, domain, *key):
    root = Path(os.environ.get("FGASF_OUTPUT", "Results")) / folder / domain / signature(domain, folder)
    root.mkdir(exist_ok=True, parents=True)
    return root / (digest(key) + ".joblib")


def config_id(c):
    # This ID also determines the within-family column order for tied losses.
    return c["kind"] + "_" + digest(c)[:12]


def configs(n):
    options = [dict(kind="single", expert=i) for i in range(n)]
    options += [dict(kind="A")]
    options += [
        dict(kind="B", forget=f, temperature=t) for f in (0.0, 0.5, 1.0) for t in (0.1, 1.0, 5.0)
    ]
    options += [dict(kind="C", l2=x) for x in (0.001, 0.01, 0.1, 1.0)]
    options += [dict(kind="D", l2=x, bound=b) for x in (0.01, 0.1, 1.0) for b in (0.5, 1.0, 2.0)]
    order = ["single", "A", "B", "C", "D"]
    return sorted(options, key=lambda c: (order.index(c["kind"]), config_id(c)))


@lru_cache(maxsize=3)
def partitions(domain):
    outer, inner = {}, {}
    for fold in folds(domain):
        groups = [tuple(p["validation_subjects"]) for p in fold["inner_plans"]]
        pool = tuple(sorted(s for g in groups for s in g))
        if len(set(pool)) != len(pool) or fold["outer"] in pool:
            raise ValueError("Overlapping outer and inner subjects")
        outer[pool] = groups
        for p in fold["inner_plans"]:
            training = tuple(sorted(p["train_subjects"]))
            if set(training) != set(pool) - set(p["validation_subjects"]):
                raise ValueError("Incorrect training pool")
            teachers = [tuple(t["evaluation_subjects"]) for t in p["teachers"]]
            if sorted(s for g in teachers for s in g) != list(training):
                raise ValueError("Incorrect teacher groups")
            inner.setdefault(training, teachers)
    return outer, inner


def groups_for(domain, pool):
    """Use the recorded group order down to the teacher level."""
    outer, inner = partitions(domain)
    pool = tuple(sorted(pool))
    if pool in outer:
        return outer[pool]
    if pool in inner:
        return inner[pool]
    split = GroupKFold(min(5, len(pool))).split(pool, groups=pool)
    return [tuple(pool[i] for i in valid) for _, valid in split]


def training_bank(domain, pool, variant):
    blocks = []
    for group in groups_for(domain, pool):
        train = tuple(sorted(set(pool) - set(group)))
        block = get_bank(domain, train, group, variant)
        if block is not None:
            if not set(block["frame"].subject).issubset(group):
                raise ValueError("Unexpected subject in an out-of-fold bank")
            blocks.append(block)
    return concatenate(blocks)


def participant_mae(frame, domain, predictions):
    """Average by cycle, seed and participant, in that order."""
    keys = ["subject", "seed", "cycle_id"]
    errors = pd.DataFrame(abs(frame.target.to_numpy()[:, None] - predictions))
    cycles = errors.groupby([frame[k] for k in keys])
    if domain == "SWIFTIES":
        values = cycles.mean()
    else:
        probe = frame.groupby(keys).probe_error.first()
        values = cycles.sum().add(probe, axis=0).div(1 + cycles.size(), axis=0)
    return values.groupby(level=[0, 1]).mean().groupby(level=0).mean().to_numpy()


def unique_mask(p):
    mask = np.ones(p.shape, bool)
    for j in range(1, p.shape[1]):
        duplicate = abs(p[:, :j] - p[:, j, None]) <= 1e-12
        mask[:, j] = ~np.any(duplicate & mask[:, :j], axis=1)
    return mask


def simplex(p, y, w):
    """Global nonnegative mixture minimizing weighted absolute error."""
    n, k = p.shape
    eye = sparse.eye(n, format="csr")
    mat = sparse.vstack([sparse.hstack([p, -eye]), sparse.hstack([-p, -eye])], format="csr")
    eq = sparse.csr_matrix(np.r_[np.ones(k), np.zeros(n)][None])
    res = linprog(
        np.r_[np.zeros(k), w],
        A_ub=mat,
        b_ub=np.r_[y, -y],
        A_eq=eq,
        b_eq=[1.0],
        bounds=(0, None),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:k]


def design(scaler, x):
    return np.column_stack([np.ones(len(x)), scaler.transform(x)])


def fit_gate(z, p, y, w, reg, warm):
    keep = unique_mask(p)
    shape = z.shape[1], p.shape[1]

    def objective(flat):
        theta = flat.reshape(shape)
        mass = softmax(np.where(keep, z @ theta, -np.inf), axis=1)
        pred = (mass * p).sum(axis=1)
        err = pred - y
        loss = np.sqrt(err * err + 0.01**2)
        delta = w * err / loss
        grad = z.T @ (delta[:, None] * mass * (p - pred[:, None]))
        grad[1:] += 2 * reg * theta[1:]
        return float(w @ loss + reg * np.sum(theta[1:] ** 2)), grad.ravel()

    theta = np.zeros(np.prod(shape))
    steps, initial = 0, None
    for budget in ([160] if warm else []) + [640, 2000]:
        out = minimize(
            objective,
            theta,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=max(1, budget - steps), gtol=1e-5, ftol=1e-10),
        )
        theta = out.x
        if budget == 160:
            initial = theta.reshape(shape).copy()
        steps += out.nit
        _, grad = objective(theta)
        if abs(grad).max() <= 1e-5 or (out.success and "RELATIVE REDUCTION" in out.message.upper()):
            return theta.reshape(shape), initial
    return None, initial


def fit_residual(z, target, w, reg):
    def objective(theta):
        err = z @ theta - target
        loss = np.where(abs(err) <= 1, 0.5 * err * err, abs(err) - 0.5)
        penalty = theta.copy()
        penalty[0] = 0
        grad = z.T @ (w * np.clip(err, -1, 1)) + reg * penalty
        return float(w @ loss + 0.5 * reg * (penalty @ penalty)), grad

    out = minimize(
        objective,
        np.zeros(z.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=160, ftol=1e-10),
    )
    if not np.isfinite(out.x).all():
        raise FloatingPointError("Non-finite residual coefficients")
    return out.x


def warm_start(domain, pool, variant):
    """Reproduce the initial 160-iteration fits when the input history is unchanged."""
    outer, inner = partitions(domain)
    if variant != "Full" or domain == "SWIFTIES":
        return set()
    gates = [config_id(c) for c in configs(7) if c["kind"] == "C"]
    if pool in inner:
        return set(gates)
    if pool not in outer:
        return set()
    # The final fit only continues the best initial gate, selected within this pool.
    losses = []
    for group in outer[pool]:
        train = tuple(sorted(set(pool) - set(group)))
        block = get_bank(domain, train, group, variant)
        if block is None:
            continue
        model = fit(domain, train, variant)
        z = design(model["state"], block["picked_X"])
        p = block["picked_P"]
        keep = unique_mask(p)
        pred = [mixture(z @ model["initial"][name], keep, p) for name in gates]
        losses.append(participant_mae(block["frame"], domain, np.column_stack(pred)))
    risk = np.concatenate(losses).mean(0)
    return {gates[np.flatnonzero(risk <= risk.min() + 1e-12)[0]]}


@lru_cache(maxsize=40)
def fit(domain, pool, variant):
    path = checkpoint("Library", domain, pool, variant)
    if path.exists():
        return joblib.load(path)
    warm = warm_start(domain, pool, variant)
    bank = training_bank(domain, pool, variant)
    p, x, u = bank["picked_P"], bank["picked_X"], bank["picked_U"]
    y = bank["frame"].target.to_numpy()
    w = bank["weights"] / bank["weights"].sum()
    state = StandardScaler().fit(x, sample_weight=w)
    residual = StandardScaler().fit(u, sample_weight=w)
    z, v = design(state, x), design(residual, u)
    gates, initial, corrections = {}, {}, {}
    options = configs(p.shape[1])
    weights = simplex(p, y, w)
    for c in options:
        name = config_id(c)
        if c["kind"] == "C":
            gates[name], start = fit_gate(z, p, y, w, c["l2"], name in warm)
            if start is not None:
                initial[name] = start
        if c["kind"] == "D" and c["l2"] not in corrections:
            corrections[c["l2"]] = fit_residual(v, y - p[:, 2], w, c["l2"])
    model = dict(
        state=state,
        residual=residual,
        gates=gates,
        initial=initial,
        weights=weights,
        corrections=corrections,
        options=options,
    )
    save(model, path)
    return model


def mixture(logits, keep, p):
    mass = softmax(np.where(keep, logits, -np.inf), axis=1)
    return (mass * p).sum(axis=1)


def predict(model, bank):
    """Single, simplex, recent-loss, state-gated and bounded residual candidates."""
    p, x, u, loss = (bank[k] for k in ("picked_P", "picked_X", "picked_U", "picked_L"))
    z = design(model["state"], x)
    v = design(model["residual"], u)
    available = x[:, bank["xnames"].index("feedback_missing")] == 0
    keep = unique_mask(p)
    preds = {}
    for c in model["options"]:
        name, kind = config_id(c), c["kind"]
        if kind == "single":
            pred = p[:, c["expert"]]
        elif kind == "A":
            pred = p @ model["weights"]
        elif kind == "B":
            f = c["forget"]
            power = np.array([f**2, f, 1.0])[None, :, None]
            den = (np.isfinite(loss) * power).sum(axis=1)
            avg = (np.nan_to_num(loss, nan=0.0) * power).sum(axis=1) / np.maximum(den, 1.0)
            pred = mixture(np.where(den > 0, -c["temperature"] * avg / 14.0, 0.0), keep, p)
        elif kind == "C":
            theta = model["gates"][name]
            pred = p @ model["weights"] if theta is None else mixture(z @ theta, keep, p)
        else:
            correction = v @ model["corrections"][c["l2"]]
            pred = p[:, 2] + np.clip(correction, -c["bound"], c["bound"]) * available
        preds[name] = pred
    matrix = np.column_stack(list(preds.values()))
    if not np.isfinite(matrix).all():
        raise FloatingPointError("Non-finite library prediction")
    return matrix, list(preds)


@lru_cache(maxsize=128)
def _matrix(domain, pool, evaluation, variant):
    if set(pool) & set(evaluation):
        raise ValueError("Training and evaluation subjects overlap")
    bank = get_bank(domain, pool, evaluation, variant)
    if bank is None:
        return None
    matrix, names = predict(fit(domain, pool, variant), bank)
    return bank, matrix, names


def prediction_matrix(domain, pool, evaluation, variant="Full"):
    return _matrix(domain, tuple(sorted(pool)), tuple(sorted(evaluation)), variant)
