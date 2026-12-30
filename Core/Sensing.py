"""Causal feedback, participant-level calibration and prediction candidates."""

from collections import defaultdict
import copy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from Dataset.data_provider import data, folds
from Core.Model import base_values, signature, training_predictions
from Core.Calibration import correction, fit_prior, mlp_step, update

SEEDS = [20260817, 111, 222]
ROLE_KEYS = ["subject", "seed", "task", "cycle_id", "endpoint_id", "probe", "clock", "action"]
HISTORY = ["H0", "H1", "H2", "H3"]
EXPERTS = {
    "Full": HISTORY + ["M0", "MC", "MV"],
    "P0": HISTORY,
    "H": HISTORY,
    "MetaOff": HISTORY + ["RawXGB"],
    "ZeroInit": HISTORY + ["M0", "MC", "MV"],
}
ROOT = Path(os.environ.get("FGASF_OUTPUT", "Results"))


def digest(v):
    return hashlib.sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def select_action(y, predictions, costs, budget=1.0):
    """Choose the largest positive reduction in absolute probe error."""
    error = abs(y - predictions)
    gain = error[0] - error
    gain[costs > budget + 1e-12] = -np.inf
    choice = 1 + int(np.argmax(gain[1:]))
    return choice if gain[choice] > 0 else 0


@lru_cache(maxsize=3)
def partitions(dom):
    inner, teachers = {}, set()
    for fold in folds(dom):
        for plan in fold["inner_plans"]:
            inner.setdefault(tuple(sorted(plan["train_subjects"])), plan["teachers"])
            for group in plan["teachers"]:
                teachers.add(tuple(sorted(group["fit_subjects"])))
    return inner, teachers


def fit_data(dom, pool):
    """Form cross-fitted teacher predictions without reading the excluded participants."""
    a, d, s = data(dom)
    inner, teachers = partitions(dom)
    if pool in inner:
        train = d[d.subject.isin(pool)]
        pred = np.zeros((len(d), len(a["action_names"])))
        for group in inner[pool]:
            fit = group["fit_subjects"]
            valid = group["evaluation_subjects"]
            assert not set(fit).intersection(valid) and set(fit).union(valid) == set(pool)
            idx = d.loc[d.subject.isin(valid), "row_id"]
            pred[idx] = base_values(dom, fit)[idx]
    elif len(pool) == 1:
        train = d[d.subject.isin(pool)]
        pred = base_values(dom, pool).copy()
    else:
        train, pred = training_predictions(dom, pool)
        pred = pred.copy()
        pred[~d.subject.isin(pool)] = 0.0
    assert np.isfinite(pred[train.row_id]).all()
    probes = train
    if dom != "Yasar":
        probes = train[train.row_id.isin({c["probe"] for c in a["reg"]})]
    return probes, pred


def tune(a, pool, base, x, priors):
    """Compare bounded updates on the fitting participants, sharing the three step sizes across seeds."""
    eta = np.array([0.05, 0.1, 0.175])
    alpha = np.array([0.7, 1.0])
    cycles = [c for c in a["reg"] if c["subject"] in pool]
    tasks = defaultdict(list)
    for i, c in enumerate(cycles):
        tasks[c["subject"], c["task"]].append(i)
    clock, y = a["clock"], a["target"]
    prob = np.array([c["probe"] for c in cycles])
    fut = np.array([c["futures"] for c in cycles])
    actions = np.array([select_action(y[i], base[i], a["costs"]) for i in prob])
    # The latest delivered probe at the future endpoint can differ from the
    # decision probe on overlapping SWIFTIES intervals. Ties are predicted first.
    prev = np.full(len(prob), -1, int)
    latest = np.empty_like(fut)
    supports = defaultdict(list)
    for ids in tasks.values():
        ids = sorted(ids, key=lambda i: clock[prob[i]])
        times = clock[prob[ids]]
        for k, i in enumerate(ids):
            if k:
                prev[i] = ids[k - 1]
            use = ids[max(0, k - 2) : k + 1]
            supports[(k if a["domain"] == "Yasar" else 0, len(use))].append((i, prob[use]))
            pos = np.searchsorted(times, clock[fut[i]], side="left") - 1
            assert (pos >= 0).all()
            latest[i] = np.asarray(ids)[pos]
    # Independent heads, seeds and learning rates are batched. The recurrent
    # updates themselves remain sequential within each Yasar task.
    state = np.empty((len(cycles), len(priors), len(eta), *x.shape[1:]))
    mean = np.zeros((len(cycles), x.shape[1]))
    for (k, n), batch in sorted(supports.items()):
        ids, rows = map(np.asarray, zip(*batch))
        sx = x[rows]
        r = y[rows, None] - base[rows, 1:]
        mean[ids] = r.mean(1)
        gram = np.einsum("bnad,bnae->bade", sx, sx) / n + 0.01 * np.eye(x.shape[-1])
        bound = 0.9 / np.linalg.eigvalsh(gram)[..., -1]
        rate = np.minimum(eta[None, :, None], bound[:, None, :])
        init = state[prev[ids]] if k else priors[None, :, None, :, :]
        t = np.broadcast_to(init, state[ids].shape).copy()
        for _ in range(5):
            err = np.einsum("bnad,bsjad->bsjna", sx, t) - r[:, None, None]
            grad = 2 * np.einsum("bsjna,bnad->bsjad", err, sx) / n + 0.02 * t
            t -= rate[:, None, :, :, None] * grad
        state[ids] = t
    arm = actions[:, None]
    head = np.maximum(arm - 1, 0)
    raw = np.einsum("nfijd,nfd->nfij", state[latest, :, :, head], x[fut, head])
    av = np.clip(mean[latest, head], -2, 2)[:, :, None, None, None]
    delta = alpha * np.clip(raw[..., None], -2, 2) + (1 - alpha) * av
    residual = (base[fut, arm] - y[fut])[:, :, None, None, None]
    err = abs(residual + delta * (arm > 0)[:, :, None, None, None]).sum(1)
    if a["domain"] != "SWIFTIES":
        err += abs(y[prob] - base[prob, 0])[:, None, None, None]
    err /= fut.shape[1] + int(a["domain"] != "SWIFTIES")
    subjects = np.array([c["subject"] for c in cycles])
    risk = np.mean([err[subjects == s].mean(0) for s in sorted(set(subjects))], axis=(0, 1))
    i, j = np.argwhere(risk <= risk.min() + 1e-12)[0]
    return dict(eta=float(eta[i]), alpha=float(alpha[j]))


def save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    joblib.dump(obj, temp, compress=1)
    temp.replace(path)


@lru_cache(maxsize=64)
def prior(dom, pool):
    path = ROOT / dom / "Heads" / signature(dom, "Heads") / (digest(pool) + ".joblib")
    if path.exists():
        return joblib.load(path)
    a, d, s = data(dom)
    inner, teachers = partitions(dom)
    rows, pred = fit_data(dom, pool)
    db = dict(name=dom, features=s["features"], target_col=s["target"])
    heads = [
        fit_prior(db, rows, pred[rows.row_id], seed, epochs=100 if len(pool) > 1 else 0)[0]
        for seed in SEEDS
    ]
    states = np.stack([m.initialization for m in heads])
    if len(pool) == 1:
        full = zero = dict(eta=0.05, alpha=0.7)
    else:
        # The outer and inner teacher sets are cross-fitted separately.
        # For the bounded step-size search only, inner teacher sets use the
        # fitting model on non-probe rows. No held-out participant is used.
        val = pred
        if pool in inner or pool in teachers:
            val = base_values(dom, pool).copy()
            val[rows.row_id] = pred[rows.row_id]
        full = tune(a, pool, val, heads[0].design(d, val), states)
        if pool in inner:
            _, pred = training_predictions(dom, pool)
        zero = tune(a, pool, pred, heads[0].design(d, pred), np.zeros_like(states[:1]))
    result = heads, dict(Full=full, ZeroInit=zero)
    save(result, path)
    return result


def replay(
    a,
    kind="Meta",
    eta=0.05,
    alpha=1.0,
    cap=False,
    B=3,
    l2=0.01,
    clip=2.0,
    priors=None,
    freeze_head=False,
    no_feedback=False,
    calibration_feedback=True,
    delay=0,
    drop=0.0,
    noise=0.0,
    mask_seed=20260817,
    policy="Utility",
    budget=1.0,
    fixed_action=None,
    initializations=None,
    context_mode=None,
):
    """Predict at a probe, select using feedback, then adapt for future endpoints."""
    base = a["base"]
    target = a["target"]
    x = a["design"]
    domain = a["domain"]
    reg = a["reg"]
    acts = a["action_names"].tolist()
    heads = base.shape[1] - 1
    prediction = base.copy()
    probe_prediction = {}
    actions = np.zeros(len(reg), int)
    cycle_by_probe = {int(c["probe"]): i for i, c in enumerate(reg)}
    events = []
    selected_priors = a["priors"] if priors is None else priors
    costs = np.asarray(a["costs"], float).copy()
    assert costs.shape == (len(acts),) and np.isfinite(costs).all()
    for si, sub in enumerate(a["subjects"]):
        ids = np.flatnonzero(a["subject_index"] == si)
        for task in sorted(set(a["tasks"][ids])):
            ii = ids[a["tasks"][ids] == task]
            ii = ii[np.argsort(a["clock"][ii], kind="stable")]
            cycles = sorted(
                [c for c in reg if c["subject"] == sub and c["task"] == task],
                key=lambda c: c["probe_time"],
            )
            if not cycles:
                continue
            prior = copy.deepcopy(
                selected_priors[si] if initializations is None else initializations[str(sub)]
            )
            state = copy.deepcopy(prior)
            support = []
            mean = np.zeros(heads)
            context_support = []
            latest = None
            probe_count = 0
            queue = []
            taskseed = int(
                digest(dict(domain=domain, sub=str(sub), task=str(task), seed=int(mask_seed)))[:16],
                16,
            ) % (2**32)
            rng = np.random.default_rng(taskseed)
            probe_ids = {int(c["probe"]) for c in cycles}

            def forecast(rid):
                cor, raw = correction(kind, state, x[rid], mean, alpha, clip)
                out = base[rid].copy()
                out[1:] += cor
                if context_mode:
                    if context_support:
                        if context_mode == "RPE_persistence":
                            out[0] = context_support[-1][1]
                        else:
                            rr = [y - base[p, 0] for p, y in context_support]
                            value = np.mean(rr) if context_mode == "Context_mean" else rr[-1]
                            out[0] += np.clip(value, -2, 2)
                return out, raw, cor

            def feedback_and_action(rid):
                nonlocal state, support, mean, latest, probe_count, context_support
                ci = cycle_by_probe[rid]
                drop_report = bool(rng.random() < drop)
                delivered = (
                    float(target[rid]) + float(rng.choice([-noise, noise]))
                    if noise
                    else float(target[rid])
                )
                if not drop_report and not no_feedback:
                    queue.append((probe_count + delay, rid, delivered))
                due = [q for q in queue if q[0] <= probe_count]
                queue[:] = [q for q in queue if q[0] > probe_count]
                for _, p, y in due:
                    latest = (p, y)
                    support = (support + [(p, y)])[-B:]
                    context_support = (context_support + [(p, y)])[-B:]
                if context_mode or policy == "Context":
                    choice = 0
                elif fixed_action is not None:
                    choice = acts.index(fixed_action)
                elif latest is None:
                    choice = 0
                else:
                    p, y = latest
                    pred = probe_prediction[p] if policy == "Calibrated" else base[p]
                    error = abs(y - pred)
                    eligible = costs <= budget + 1e-12
                    if policy == "Absolute-error":
                        score = np.where(eligible[1:], error[1:], np.inf)
                        choice = 1 + int(np.argmin(score)) if np.isfinite(score).any() else 0
                    else:
                        choice = select_action(y, pred, costs, budget)
                actions[ci] = choice
                if support and due and kind != "Original" and calibration_feedback:
                    sr = [p for p, y in support]
                    sx = x[sr]
                    rr = np.array([y for p, y in support])[:, None] - base[sr, 1:]
                    mean = rr[-1] if kind == "Last" else rr.mean(0)
                    if not freeze_head and kind not in ["Mean", "Last"]:
                        start = state if domain == "Yasar" else prior
                        if kind == "MLP":
                            state = copy.deepcopy(start)
                            for _ in range(5):
                                state = mlp_step(
                                    state, sx, rr, np.full(len(sx), 1 / len(sx)), eta, l2
                                )

                        else:
                            state = update(start, sx, rr, eta=eta, steps=5, l2=l2, cap=cap)
                events.append(
                    dict(
                        subject=str(sub),
                        task=str(task),
                        probe=rid,
                        probe_clock=float(a["clock"][rid]),
                        prediction_before_report=True,
                        report_due_probe_index=probe_count + delay,
                        report_dropped=drop_report,
                        no_feedback=no_feedback,
                        reports_delivered=[dict(probe=p, value=y) for _, p, y in due],
                        support_ids=[p for p, y in support],
                        selected_action=acts[choice],
                        budget=budget,
                        mask_seed=mask_seed,
                    )
                )
                probe_count += 1

            if domain == "Yasar":
                for c in cycles:
                    rid = int(c["probe"])
                    probe_prediction[rid] = forecast(rid)[0]
                    feedback_and_action(rid)
                    for f in c["futures"]:
                        pred, raw, cor = forecast(int(f))
                        prediction[int(f)] = pred
            else:
                for rid in ii:
                    pred, raw, cor = forecast(int(rid))
                    prediction[rid] = pred
                    if int(rid) in probe_ids:
                        probe_prediction[int(rid)] = pred.copy()
                        feedback_and_action(int(rid))
    if not context_mode:
        np.testing.assert_array_equal(prediction[:, 0], base[:, 0])
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Non-finite replay prediction")
    return dict(
        prediction=prediction,
        actions=actions,
        events=events,
        costs=costs,
        probe_prediction=probe_prediction,
    )


def native_weights(frame, domain):
    count = (
        frame.groupby(["subject", "seed", "cycle_id"]).endpoint_id.transform("size").to_numpy(float)
    )
    cycles = frame[["subject", "cycle_id"]].drop_duplicates().groupby("subject").size()
    denominator = count + (0 if domain == "SWIFTIES" else 1)
    w = 1 / denominator / np.array([cycles[s] for s in frame.subject]) / frame.subject.nunique()
    return w / w.sum()


def build_bank(
    dom, pool, evaluation, variant, base_override=None, target_override=None, fixed_actions=None
):
    """Queries at time t precede any same-clock reports, including overlapping cycles."""
    a, d, _ = data(dom)
    target = a["target"] if target_override is None else target_override
    phys = variant not in ("P0", "H")
    action_features = variant != "H"
    meta = variant in ("Full", "ZeroInit")
    narm = len(a["action_names"])
    costs = a["costs"]
    reg = [c for c in a["reg"] if c["subject"] in evaluation]
    if not reg:
        return None
    base = base_values(dom, pool) if base_override is None else base_override
    if fixed_actions is None:
        fixed_actions = {
            c["probe"]: select_action(target[c["probe"]], base[c["probe"]], costs) for c in reg
        }
    if not phys:
        # Retain the committed schedule for scoring only.
        base = np.repeat(base[:, :1], narm, axis=1)
    experts = EXPERTS[variant]
    e = len(experts)
    rows = []
    PP = []
    LL = []
    XX = []
    UU = []
    if meta:
        heads, params = prior(dom, pool)
        choice = params[variant]
    xnames = (
        [
            "feedback_age",
            "support_count",
            "latest_RPE",
            "RPE_change",
            "mean_loss",
            "prediction_std",
            "Context_change",
        ]
        + (["selected_prediction_change"] if phys else [])
        + ["elapsed", "feedback_missing"]
        + (["action_" + str(i) for i in range(narm)] if action_features else [])
    )
    for seed_index, seed in enumerate(SEEDS):
        if meta:
            adapter = heads[seed_index]
            shared = adapter.context(d)
        for sub in sorted(evaluation):
            for task in sorted({c["task"] for c in reg if c["subject"] == sub}):
                hist = []
                losses = []
                cached = {}
                count = 0
                if meta:
                    init = (
                        np.zeros_like(adapter.initialization)
                        if variant == "ZeroInit"
                        else adapter.initialization.copy()
                    )
                    states = np.repeat(init[None], 3, axis=0)
                    mean = np.zeros(narm - 1)
                query = {}
                probes = {}
                for ci, c in enumerate(reg):
                    if c["subject"] != sub or c["task"] != task:
                        continue
                    rid = int(c["probe"])
                    probes[rid] = c
                    act = int(fixed_actions[rid])
                    for q in c["futures"]:
                        q = int(q)
                        query.setdefault(float(a["clock"][q]), []).append(
                            dict(
                                subject=str(sub),
                                task=str(task),
                                cycle_id=c["cycle_id"],
                                endpoint_id=q,
                                probe=rid,
                                action=act,
                                target=float(target[q]),
                                probe_error=float(abs(float(target[rid]) - base[rid, 0])),
                                cycle_weight=1 / sum(v["subject"] == sub for v in reg),
                                seed=seed,
                                clock=float(a["clock"][q]),
                                original_cycle_index=ci,
                            )
                        )
                times = {}
                for rid in probes:
                    times.setdefault(float(a["clock"][rid]), []).append(rid)

                def snapshot(rid, act):
                    context = float(base[rid, 0])
                    latest = hist[-1] if hist else None
                    if latest:
                        p, y = latest
                        rr = np.array([yy - base[pp, 0] for pp, yy in hist])
                        hh = [
                            context,
                            context + np.clip(rr[-1], -2, 2),
                            context + np.clip(rr.mean(), -2, 2),
                            y,
                        ]
                        age = max(0.0, float(a["clock"][rid] - a["clock"][p]))
                        dc = context - base[p, 0]
                        trend = hist[-1][1] - hist[-2][1] if len(hist) > 1 else 0.0
                        dm = float(base[rid, act] - base[p, act]) if phys else None
                    else:
                        hh = [context] * 4
                        age = dc = trend = 0.0
                        dm = 0.0 if phys else None
                    pp = list(hh)
                    if meta:
                        if act == 0:
                            pp.extend([context] * 3)
                        else:
                            head = act - 1
                            x = np.r_[
                                shared[rid],
                                (base[rid, act] - adapter.pred_mean[head])
                                / adapter.pred_scale[head],
                            ]
                            raw = np.einsum("jd,d->j", states[:, head], x)
                            alpha = [1.0, 1.0, choice["alpha"]]
                            pp.extend(
                                float(
                                    base[rid, act]
                                    + al * np.clip(r, -2, 2)
                                    + (1 - al) * np.clip(mean[head], -2, 2)
                                )
                                for r, al in zip(raw, alpha)
                            )
                    elif variant == "MetaOff":
                        pp.append(float(base[rid, act]))
                    pp = np.asarray(pp, float)
                    ll = np.full((3, e), np.nan)
                    if losses:
                        ll[-len(losses) :] = np.stack([v[act] for v in losses])
                    xl = (
                        [
                            age,
                            min(count, 3),
                            latest[1] if latest else 0.0,
                            trend,
                            float(np.nanmean(ll)) if losses else 0.0,
                            float(pp.std()),
                            dc,
                        ]
                        + ([dm] if phys else [])
                        + [float(a["clock"][rid]), float(not hist)]
                    )
                    ul = (
                        [
                            dm,
                            dc,
                            dm - dc,
                            trend,
                            age,
                            dm * age,
                            dc * age,
                            dm * dc,
                            float(a["clock"][rid]),
                            float(not hist),
                        ]
                        if phys
                        else [dc, trend, age, dc * age, float(a["clock"][rid]), float(not hist)]
                    )
                    if action_features:
                        xl += np.eye(narm)[act].tolist()
                        ul += np.eye(narm)[act].tolist()
                    return pp, ll, np.asarray(xl, float), np.asarray(ul, float), age

                for clock in sorted(set(query) | set(times)):
                    for r in query.get(clock, []):
                        pp, ll, xx, uu, age = snapshot(r["endpoint_id"], r["action"])
                        r.update(feedback_count=count, feedback_age=age)
                        rows.append(r)
                        PP.append(pp)
                        LL.append(ll)
                        XX.append(xx)
                        UU.append(uu)
                    for rid in sorted(times.get(clock, [])):
                        cached[rid] = np.stack([snapshot(rid, j)[0] for j in range(narm)])
                    for rid in sorted(times.get(clock, [])):
                        y = float(target[rid])
                        losses = (losses + [abs(y - cached[rid])])[-3:]
                        hist = (hist + [(rid, y)])[-3:]
                        count += 1
                        if meta:
                            ids = [p for p, yy in hist]
                            values = np.array([yy for p, yy in hist])
                            sx = np.concatenate(
                                [
                                    np.repeat(shared[ids, None, :], narm - 1, axis=1),
                                    ((base[ids, 1:] - adapter.pred_mean) / adapter.pred_scale)[
                                        :, :, None
                                    ],
                                ],
                                axis=2,
                            )
                            res = values[:, None] - base[ids, 1:]
                            mean = res.mean(axis=0)
                            for j, (eta, cap) in enumerate(
                                [(0.05, False), (0.1, True), (choice["eta"], True)]
                            ):
                                states[j] = update(
                                    states[j] if dom == "Yasar" else init,
                                    sx,
                                    res,
                                    eta=eta,
                                    steps=5,
                                    l2=0.01,
                                    cap=cap,
                                )
    f = pd.DataFrame(rows)
    assert not f[ROLE_KEYS].duplicated().any()
    return dict(
        frame=f,
        picked_P=np.asarray(PP),
        picked_L=np.asarray(LL),
        picked_X=np.asarray(XX),
        picked_U=np.asarray(UU),
        weights=native_weights(f, dom),
        costs=costs,
        domain=dom,
        xnames=xnames,
        experts=experts,
    )


def get_bank(dom, pool, evaluation, variant="Full"):
    pool = tuple(sorted(map(str, pool)))
    evaluation = tuple(sorted(map(str, evaluation)))
    if not pool or set(pool).intersection(evaluation):
        raise ValueError("Training subjects must be nonempty and disjoint from evaluation")
    folder = ROOT / dom / "Candidates" / signature(dom, "Heads")
    path = folder / (digest([pool, evaluation, variant]) + ".joblib")
    if path.exists():
        return joblib.load(path)
    b = build_bank(dom, pool, evaluation, variant)
    if b is not None:
        b["information_version"] = variant
    save(b, path)
    return b


def concatenate(blocks):
    blocks = [b for b in blocks if b is not None]
    out = dict(
        domain=blocks[0]["domain"],
        costs=blocks[0]["costs"],
        xnames=blocks[0]["xnames"],
        experts=blocks[0]["experts"],
    )
    out["frame"] = pd.concat([b["frame"] for b in blocks], ignore_index=True)
    for k in ["picked_P", "picked_X", "picked_U", "picked_L"]:
        out[k] = np.concatenate([b[k] for b in blocks])
    out["weights"] = native_weights(out["frame"], out["domain"])
    return out
