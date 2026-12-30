"""Reptile initialization and task-local residual heads."""

import numpy as np
from sklearn.preprocessing import StandardScaler
from Core.Model import matrix, predict_matrix


def update(theta, x, r, eta=0.05, steps=5, l2=0.01, cap=False):
    """Take gradient steps on mean squared error, independently per sensing arm."""
    theta = np.asarray(theta, float).copy()
    n = len(x)
    lr = np.full(len(theta), eta)
    if cap:
        gram = np.einsum("nad,nae->ade", x, x) / n + l2 * np.eye(x.shape[-1])[None]
        lr = np.minimum(lr, 0.9 / np.linalg.eigvalsh(gram)[:, -1])
    for _ in range(steps):
        error = np.einsum("nad,ad->na", x, theta) - r
        theta -= lr[:, None] * (2 * np.einsum("na,nad->ad", error, x) / n + 2 * l2 * theta)
    if not np.isfinite(theta).all():
        raise FloatingPointError("Non-finite residual head")
    return theta


class Calibrator:
    def __init__(self, domain):
        self.domain = domain

    def fit_scaler(self, db, rows, p):
        self.fit_subjects = sorted(rows.subject.unique())
        self.fit_row_ids = rows.row_id.tolist()
        self.pred_mean = p[:, 1:].mean(0)
        self.pred_scale = np.maximum(p[:, 1:].std(0), 1.0)
        if self.domain == "Yasar":
            self.time_mean = float(rows.borg_time_s.mean())
            self.time_scale = max(float(rows.borg_time_s.std(ddof=0)), 1.0)
            self.ct = None
        else:
            _, self.ct = matrix(rows, dict(dataset=self.domain), db["features"]["C"])
            context = predict_matrix(rows, db["features"]["C"], self.ct)
            self.scaler = StandardScaler().fit(context)
            self.columns = db["features"]["C"]
        return self

    def context(self, rows):
        if self.domain == "Yasar":
            tasks = tuple(
                f"task{i}_{s}" for i, s in enumerate(("35i", "45i", "55i", "35e", "45e", "55e"), 1)
            )
            loads = ("30-40", "40-50", "50-60")
            shared = np.column_stack(
                [
                    np.ones(len(rows)),
                    (rows.borg_time_s.to_numpy(float) - self.time_mean) / self.time_scale,
                    *[rows.task_id.eq(t).to_numpy(float) for t in tasks],
                    *[rows.load_range.eq(t).to_numpy(float) for t in loads],
                ]
            )
        else:
            shared = np.column_stack(
                [
                    np.ones(len(rows)),
                    self.scaler.transform(predict_matrix(rows, self.columns, self.ct)),
                ]
            )
        return shared

    def design(self, rows, p):
        shared = self.context(rows)
        x = np.repeat(shared[:, None, :], p.shape[1] - 1, axis=1)
        return np.concatenate(
            [x, ((p[:, 1:] - self.pred_mean) / self.pred_scale)[:, :, None]], axis=2
        )


def fit_prior(db, rows, p, seed=20260817, epochs=100):
    """Sample participant tasks in the original training order."""
    adapter = Calibrator(db["name"]).fit_scaler(db, rows, p)
    x = adapter.design(rows, p)
    r = rows[db["target_col"]].to_numpy(float)[:, None] - p[:, 1:]
    subs = sorted(
        rows.subject.unique(),
        key=(lambda s: int(s.split("_")[-1])) if db["name"] == "Yasar" else None,
    )
    indices = {s: np.flatnonzero(rows.subject.to_numpy() == s) for s in subs}
    theta = np.zeros(x.shape[1:])
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        eps = 0.1 * (1 - epoch / epochs)
        for sub in rng.permutation(subs):
            ids = indices[sub]
            ids = rng.choice(ids, min(3, len(ids)), replace=False)
            after = update(theta, x[ids], r[ids])
            theta += eps * (after - theta)
    adapter.initialization = theta
    return adapter, x, r


def mlp_forward(state, x):
    h = np.tanh(np.einsum("nad,adh->nah", x, state["W"]) + state["b"])
    return np.einsum("nah,ah->na", h, state["V"]) + state["c"], h


def mlp_step(state, x, r, weight, eta, l2):
    p, h = mlp_forward(state, x)
    e = 2 * (p - r) * weight[:, None]
    dh = e[:, :, None] * state["V"][None] * (1 - h * h)
    gradients = dict(
        W=np.einsum("nad,nah->adh", x, dh) + 2 * l2 * state["W"],
        b=dh.sum(0) + 2 * l2 * state["b"],
        V=np.einsum("na,nah->ah", e, h) + 2 * l2 * state["V"],
        c=e.sum(0) + 2 * l2 * state["c"],
    )
    out = {k: state[k] - eta * gradients[k] for k in state}
    if not all(np.isfinite(v).all() for v in out.values()):
        raise FloatingPointError("Non-finite pooled MLP update")
    return out


def fit_pooled(rows, x, r, seed=20260817, l2=0.01, mlp=False):
    counts = rows.groupby("subject").subject.transform("size").to_numpy(float)
    weights = 1 / counts
    weights /= weights.sum()
    heads, dim = x.shape[1:]
    ridge = np.stack(
        [
            np.linalg.solve(
                (x[:, j].T * weights) @ x[:, j] + l2 * np.eye(dim), (x[:, j].T * weights) @ r[:, j]
            )
            for j in range(heads)
        ]
    )
    if not mlp:
        return ridge
    rng = np.random.default_rng(seed)
    hidden = 8
    state = dict(
        W=rng.normal(0, 1 / np.sqrt(dim), (heads, dim, hidden)),
        b=np.zeros((heads, hidden)),
        V=rng.normal(0, 1 / np.sqrt(hidden), (heads, hidden)),
        c=np.zeros(heads),
    )
    for _ in range(100):
        state = mlp_step(state, x, r, weights, 0.01, l2)
    return state


def correction(kind, state, x, mean, alpha, clip):
    if kind == "Original":
        return np.zeros(len(mean)), np.zeros(len(mean))
    if kind in ["Mean", "Last"]:
        raw = mean
    elif kind == "MLP":
        raw = mlp_forward(state, x[None])[0][0]
    else:
        raw = np.einsum("ad,ad->a", x, state)
    if kind in ["Mean", "Last"]:
        return np.clip(raw, -clip, clip) if clip is not None else raw, raw
    head = np.clip(raw, -clip, clip) if clip is not None else raw
    average = np.clip(mean, -clip, clip) if clip is not None else mean
    return alpha * head + (1 - alpha) * average, raw
