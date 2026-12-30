"""Participant-nested selection and refitting of the terminal combiner."""

from itertools import product

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog, minimize
from scipy.special import softmax

from Core import Library
from Core.Sensing import ROLE_KEYS, SEEDS, save


# Each ablation removes the excluded information before fitting any donor.
VARIANTS = {
    "Full": ("Full", "P0", "MetaOff", "ZeroInit", "H"),
    "ZeroInit": ("ZeroInit", "MetaOff", "P0", "H"),
    "MetaOff": ("MetaOff", "P0", "H"),
    "P0": ("P0", "H"),
    "H": ("H",),
}


def query(domain, pool, evaluation, variant, models=None):
    columns, names = [], []
    bank = None
    for v in VARIANTS[variant]:
        if models is None:
            result = Library.prediction_matrix(domain, pool, evaluation, v)
            if result is None:
                return None
            b, matrix, ids = result
        else:
            b = Library.get_bank(domain, pool, evaluation, v)
            if b is None:
                return None
            matrix, ids = Library.predict(models[v], b)
        if bank is None:
            bank = b.copy()
            ref = {"Full": "M0", "ZeroInit": "M0", "MetaOff": "RawXGB"}.get(v, "H0")
            bank["anchor"] = b["picked_P"][:, b["experts"].index(ref)]
            bank["upstream"] = matrix
        elif not bank["frame"][ROLE_KEYS].equals(b["frame"][ROLE_KEYS]):
            raise ValueError("Candidate roles or sensing actions differ")
        columns.extend([b["picked_P"], matrix])
        names.extend(v + ".native." + s for s in b["experts"])
        names.extend(v + ".candidate." + s for s in ids)
    bank.update(names=names, donors=np.column_stack(columns), variant=variant)
    return bank


def join(blocks):
    blocks = [b for b in blocks if b is not None]
    if not blocks:
        return None
    b = {k: blocks[0][k] for k in ("domain", "variant", "names", "xnames", "experts")}
    if any(q["names"] != b["names"] for q in blocks):
        raise ValueError("Inconsistent prediction columns")
    b["frame"] = pd.concat([q["frame"] for q in blocks], ignore_index=True)
    if b["frame"][ROLE_KEYS].duplicated().any():
        raise ValueError("Duplicate out-of-fold prediction")
    for k in ("picked_P", "picked_X", "anchor", "upstream", "donors"):
        b[k] = np.concatenate([q[k] for q in blocks])
    return b


def coefficients(bank):
    """Native MAE is the weighted endpoint error plus the fixed probe error."""
    if "coefficients" in bank:
        return bank["coefficients"]
    f = bank["frame"]
    groups = ["subject", "seed", "cycle_id"]
    size = f.groupby(groups).endpoint_id.transform("size").to_numpy(float)
    probes = bank["domain"] != "SWIFTIES"
    cycles = f[["subject", "cycle_id"]].drop_duplicates().groupby("subject").size()
    n, seeds = f.subject.nunique(), f.seed.nunique()
    w = 1 / (size + probes) / np.array([cycles[s] for s in f.subject]) / n / seeds
    offset = 0.0
    if probes:
        count = f.groupby(groups).size()
        for row in f.drop_duplicates(groups).itertuples():
            k = (row.subject, row.seed, row.cycle_id)
            offset += row.probe_error / (1 + count.loc[k]) / cycles[row.subject] / n / seeds
    bank["coefficients"] = (w, float(offset))
    return bank["coefficients"]


def risk(bank, pred):
    w, offset = coefficients(bank)
    return float(w @ abs(bank["frame"].target.to_numpy() - pred) + offset)


def differences(bank):
    return np.column_stack([bank["picked_X"], bank["picked_P"] - bank["anchor"][:, None]])


def features(bank):
    names = bank["names"]
    v = bank["variant"]
    sources = [v + ".native.H1", v + ".native.H3", "ZeroInit.native.M0", "MetaOff.native.RawXGB"]
    ids = [names.index(s) for s in sources if s in names]
    p = np.column_stack([bank["anchor"], bank["donors"][:, ids]])
    columns = [bank["xnames"].index(s) for s in ("feedback_age", "support_count")]
    return p, np.column_stack([bank["picked_X"][:, columns], p.std(1)])


def design(x, mu, sd):
    return np.column_stack([np.ones(len(x)), np.clip((x - mu) / sd, -8, 8)])


def standardize(x, w):
    mu = np.average(x, axis=0, weights=w)
    sd = np.maximum(np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w)), 1e-4)
    return design(x, mu, sd), mu, sd


def fit_convex(x, y, w, lam, cap=1.0, tol=1e-8):
    """L1-penalized donor mass with remaining mass on the reference."""
    n, k = x.shape
    if not k:
        return None
    d = sparse.csr_matrix(x)
    eye = sparse.eye(n, format="csr")
    mat = sparse.vstack(
        [
            sparse.hstack([d, -eye]),
            sparse.hstack([-d, -eye]),
            sparse.csr_matrix(np.r_[np.ones(k), np.zeros(n)][None]),
        ],
        format="csr",
    )
    rhs = np.r_[y, -y, cap]
    for method in ("highs-ds", "highs-ipm"):
        sol = linprog(
            np.r_[np.full(k, lam), w],
            A_ub=mat,
            b_ub=rhs,
            bounds=(0, None),
            method=method,
            options=dict(primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol),
        )
        if sol.success:
            if max((mat @ sol.x - rhs).max(), -sol.x.min()) >= 100 * tol:
                raise ArithmeticError("Infeasible convex weights")
            return sol.x[:k]
    return None


def ridge(z, y, w, lam):
    penalty = lam * np.eye(z.shape[1])
    penalty[0, 0] = lam * 0.1
    return np.linalg.solve(z.T @ (w[:, None] * z) + penalty, z.T @ (w * y))


def fit_gate(bank):
    p, x = features(bank)
    w, _ = coefficients(bank)
    z, mu, sd = standardize(x, w)
    y = bank["frame"].target.to_numpy()
    shape = z.shape[1], p.shape[1]
    theta = np.zeros(shape)
    theta[0, 0] = 2

    def objective(flat):
        t = flat.reshape(shape)
        mass = softmax(z @ t, axis=1)
        pred = (mass * p).sum(axis=1)
        err = pred - y
        loss = np.sqrt(err**2 + 0.01**2)
        delta = w * err / loss
        grad = z.T @ (delta[:, None] * mass * (p - pred[:, None]))
        grad[1:] += 2 * t[1:]
        return float(w @ loss + np.sum(t[1:] ** 2)), grad.ravel()

    for cap in (512, 2048):
        out = minimize(
            objective,
            theta.ravel(),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=cap, gtol=1e-5, ftol=1e-11, maxls=40),
        )
        theta = out.x.reshape(shape)
        if out.success or abs(objective(out.x)[1]).max() < 1e-5:
            return dict(kind="gate", theta=theta, mu=mu, sd=sd)
    return dict(kind="anchor")


def combine(model, bank, temporal=None):
    a, p = bank["anchor"], bank["donors"]
    kind = model["kind"]
    if kind == "anchor":
        return a.copy()
    if kind == "equal":
        return p[:, model["ids"]] @ model["weights"]
    if kind == "half":
        return 0.5 * a + 0.5 * p[:, model["index"]]
    if kind == "convex":
        return a + (p - a[:, None]) @ model["weights"]
    if kind == "ridge":
        z = design(differences(bank), model["mu"], model["sd"])
        return a + np.clip(z @ model["theta"], -2, 2)
    if kind == "gate":
        experts, x = features(bank)
        z = design(x, model["mu"], model["sd"])
        return (softmax(z @ model["theta"], axis=1) * experts).sum(1)
    if kind == "temporal":
        return a + model["mass"] * (temporal - a)
    raise ValueError(kind)


def fit(bank):
    models = {"A_Meta": dict(kind="anchor")}
    if bank is None:
        return models
    names, v = bank["names"], bank["variant"]
    # Each version-qualified native expert has one vote, including coincident histories.
    ids = [i for i, name in enumerate(names) if ".native." in name]
    models["F_equal"] = dict(kind="equal", ids=ids, weights=np.full(len(ids), 1 / len(ids)))
    for key, source in [
        ("history", v + ".native.H1"),
        ("hold", v + ".native.H3"),
        ("zero", "ZeroInit.native.M0"),
        ("raw", "MetaOff.native.RawXGB"),
    ]:
        if source in names:
            models["F_half_" + key] = dict(kind="half", index=names.index(source))

    a = bank["anchor"]
    fixed = min(models, key=lambda n: risk(bank, combine(models[n], bank)))
    pred = combine(models[fixed], bank)
    w, _ = coefficients(bank)
    y = bank["frame"].target.to_numpy() - a
    x = bank["donors"] - a[:, None]
    keep = np.where(np.max(abs(x), axis=0) > 1e-12)[0]
    for lam in (0.0, 0.01, 0.1):
        weights = fit_convex(x[:, keep], y, w, lam)
        m = dict(kind="anchor")
        if weights is not None:
            full = np.zeros(len(names))
            full[keep] = weights
            m = dict(kind="convex", weights=full)
        models["C_" + str(lam)] = m

    norm = w / w.sum()
    z, mu, sd = standardize(differences(bank), norm)
    for lam in (1.0, 10.0, 100.0):
        theta = ridge(z, y, norm, lam)
        models["R_" + str(lam)] = dict(kind="ridge", theta=theta, mu=mu, sd=sd)

    # Gate admission only uses training OOF predictions from untrained mixtures.
    if risk(bank, a) - risk(bank, pred) > 0.005:
        loss = Library.participant_mae(bank["frame"], bank["domain"], np.column_stack([a, pred]))
        if (loss[:, 0] > loss[:, 1]).mean() > 0.6:
            models["G_1.0"] = fit_gate(bank)
    return models


def bootstrap(loss):
    n, k = loss.shape
    if n <= 5:
        scores = loss[np.array(list(product(range(n), repeat=n)))].mean(axis=1)
    else:
        rng = np.random.default_rng(20261015)
        scores = rng.multinomial(n, np.ones(n) / n, 2000) @ loss / n
    winners = (scores <= scores.min(axis=1)[:, None] + 1e-12).argmax(axis=1)
    return np.bincount(winners, minlength=k) / len(winners)


def screen(train, valid):
    """Assess the temporal branch against cheaper OOF blends on this split."""
    p = train["upstream"]
    loss = Library.participant_mae(train["frame"], train["domain"], p)
    anchor = valid["upstream"] @ bootstrap(loss)
    candidates = [anchor]
    w, _ = coefficients(train)
    y = train["frame"].target.to_numpy() - train["anchor"]
    scale = max(1.0, float(w @ abs(y) / w.sum()))
    x = np.clip(p - train["anchor"][:, None], -2, 2)
    z = np.clip(valid["upstream"] - anchor[:, None], -2, 2)
    for lam in (0.01, 0.1):
        weights = fit_convex(x, y, w / scale, lam, cap=0.5, tol=1e-9)
        candidates.append(anchor if weights is None else anchor + z @ weights)
    return np.column_stack(candidates)


def history_ridge(bank):
    """S7 estimates one primary-seed ridge readout on H0...H3 relative to M0."""
    mask = bank["frame"].seed.to_numpy() == SEEDS[0]
    f = bank["frame"].loc[mask]
    a = bank["anchor"][mask]
    x = bank["picked_P"][mask, :4] - a[:, None]
    size = f.groupby(["subject", "cycle_id"]).endpoint_id.transform("size")
    cycles = f.groupby("subject").cycle_id.transform("nunique")
    w = (1 / ((size + (bank["domain"] != "SWIFTIES")) * cycles)).to_numpy()
    w = w / w.sum()
    mu = w @ x
    sd = np.maximum(np.sqrt(w @ (x - mu) ** 2), 1e-4)
    theta = ridge(design(x, mu, sd), f.target.to_numpy() - a, w, 1.0)
    return mu, sd, theta


def select(risks):
    def priority(name):
        family = ["A", "F", "C", "R", "T", "G"].index(name[0])
        penalty = -float(name[2:]) if name[0] in "CR" else 0.0
        return family, penalty, name

    best = min(risks.values())
    choice = min([n for n in risks if risks[n] <= best + 1e-10], key=priority)
    return "A_Meta" if risks["A_Meta"] - risks[choice] < 0.001 else choice


def temporal_fit(domain, pool, bank):
    from Core import TCN

    path = Library.checkpoint("Combination", domain, pool, "TCN")
    if path.exists():
        return joblib.load(path)
    model = TCN.train(bank, coefficients(bank)[0])
    save(model, path)
    return model


def train(domain, pool, variant="Full"):
    """Fit on W -> Vb, compare on U -> Va, then refit inside T."""
    pool = tuple(sorted(pool))
    groups = Library.partitions(domain)[0][pool]
    path = Library.checkpoint("Combination", domain, pool, groups, variant)
    if path.exists():
        return joblib.load(path)
    validation, inputs, forecasts, cheap = [], [], [], []
    for group in groups:
        u = tuple(sorted(set(pool) - set(group)))
        by_group = {}
        for other in groups:
            if other == group:
                continue
            w = tuple(sorted(set(u) - set(other)))
            by_group[other] = query(domain, w, other, variant)
        training = join([by_group[k] for k in sorted(by_group)])
        models = fit(training)
        valid = query(domain, u, group, variant)
        if valid is None:
            continue
        pp = {name: combine(m, valid) for name, m in models.items()}
        pp.setdefault("G_1.0", valid["anchor"].copy())
        if variant == "Full":
            # The screen uses fold order. The temporal fit uses sorted teacher groups.
            cheap.append(screen(join(by_group.values()), valid))
            inputs.append((u, training))
        validation.append(valid)
        forecasts.append(pp)

    all_valid = join(validation)
    if all_valid is None:
        raise ValueError("No validation cycles")
    predictions = {n: np.concatenate([p[n] for p in forecasts]) for n in forecasts[0]}
    temporal = False
    if variant == "Full":
        blends = np.concatenate(cheap)
        best_blend = min(risk(all_valid, p) for p in blends.T)
        best_single = min(risk(all_valid, p) for p in all_valid["upstream"].T)
        temporal = bool(best_blend >= best_single - 0.001)
        if temporal:
            from Core import TCN

            t = np.concatenate(
                [
                    TCN.predict(temporal_fit(domain, u, tr), va)
                    for (u, tr), va in zip(inputs, validation)
                ]
            )
            for mass in (0.25, 0.5):
                predictions["T_" + str(mass)] = (1 - mass) * all_valid["anchor"] + mass * t

    risks = {n: risk(all_valid, p) for n, p in predictions.items()}
    choice = select(risks)
    refit = join(
        [query(domain, tuple(sorted(set(pool) - set(g))), g, variant) for g in sorted(groups)]
    )
    models = fit(refit)
    if choice.startswith("T_"):
        models[choice] = dict(kind="temporal", mass=float(choice[2:]))
    # A gate that fails the independent refit admission reverts to the reference.
    models.setdefault(choice, dict(kind="anchor"))
    upstream = {v: Library.fit(domain, pool, v) for v in VARIANTS[variant]}
    bundle = dict(
        domain=domain,
        pool=pool,
        variant=variant,
        models=models,
        choice=choice,
        risks=risks,
        names=refit["names"],
        upstream=upstream,
        temporal=temporal,
    )
    if variant == "Full":
        bundle["history"] = history_ridge(all_valid)
    if temporal:
        bundle["tcn"] = temporal_fit(domain, pool, refit)
    save(bundle, path)
    return bundle


def predict(bundle, evaluation):
    """Apply the frozen library and combiner to unseen participants."""
    domain, pool, variant = (bundle[k] for k in ("domain", "pool", "variant"))
    evaluation = tuple(sorted(evaluation))
    if set(pool) & set(evaluation):
        raise ValueError("Training and test subjects overlap")
    b = query(domain, pool, evaluation, variant, bundle["upstream"])
    if b is None:
        return None
    if b["names"] != bundle["names"]:
        raise ValueError("Prediction library order changed")
    models, choice = bundle["models"], bundle["choice"]
    temporal = None
    if models[choice]["kind"] == "temporal":
        from Core import TCN

        temporal = TCN.predict(bundle["tcn"], b)
    frame = b["frame"].copy()
    frame["FGASF" if variant == "Full" else variant] = combine(models[choice], b, temporal)
    if variant == "Full":
        a = b["anchor"]
        frame["Original_Meta"] = a
        for family, prefix in [("Fixed", "F_"), ("Convex", "C_"), ("Ridge", "R_")]:
            candidates = [n for n in models if n.startswith(prefix)]
            pick = min(candidates, key=lambda n: (bundle["risks"][n], n))
            frame["Family_" + family] = combine(models[pick], b)
        mu, sd, theta = bundle["history"]
        z = design(b["picked_P"][:, :4] - a[:, None], mu, sd)
        frame["S7"] = a + np.clip(z @ theta, -2, 2)
    return frame
