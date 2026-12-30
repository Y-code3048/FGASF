"""Native cycle scores, participant summaries and paired comparisons."""

import numpy as np
import pandas as pd
from scipy import stats


def evaluate(frame, column, domain, costs):
    """Average endpoints within cycle and cycles within participant before taking RMSE."""
    ids = ["subject", "seed", "cycle_id"]
    err = frame[column].to_numpy(float) - frame.target.to_numpy(float)
    if not np.isfinite(err).all():
        raise ValueError(f"Non-finite prediction in {column}")
    f = frame.assign(ae=abs(err), sq=err**2)
    by_cycle = f.groupby(ids, sort=False).agg(
        n=("ae", "size"),
        mae=("ae", "sum"),
        mse=("sq", "sum"),
        probe=("probe_error", "first"),
        action=("action", "first"),
    )
    by_cycle["future_MAE"] = by_cycle.mae / by_cycle.n
    common = int(domain != "SWIFTIES")
    by_cycle["MAE"] = (by_cycle.mae + common * by_cycle.probe) / (by_cycle.n + common)
    by_cycle["MSE"] = (by_cycle.mse + common * by_cycle.probe**2) / (by_cycle.n + common)
    by_cycle["Load"] = np.asarray(costs)[by_cycle.action.to_numpy(int)]
    out = (
        by_cycle.groupby(["subject", "seed"])[["MAE", "MSE", "future_MAE", "Load"]]
        .mean()
        .reset_index()
    )
    out["RMSE"] = np.sqrt(out.pop("MSE"))
    return out.assign(dataset=domain, method=column)


def summary(results):
    cols = ["MAE", "RMSE", "future_MAE", "Load"]
    return (
        results.groupby(["dataset", "method", "seed"], sort=False)[
            [c for c in cols if c in results]
        ]
        .mean()
        .reset_index()
    )


def holm(p):
    p = np.asarray(p, dtype=float)
    idx = np.argsort(p)
    out = np.empty_like(p)
    out[idx] = np.minimum(1, np.maximum.accumulate(p[idx] * np.arange(len(p), 0, -1)))
    return out


def interval(diff, seed=20260817):
    x = np.asarray(diff, float)
    samples = np.random.default_rng(seed).choice(x, (10000, len(x))).mean(1)
    return np.quantile(samples, [0.025, 0.975])


def signed_rank(d):
    """Exact sign distribution conditional on tied nonzero absolute ranks."""
    v = np.round(np.asarray(d, float), 12)
    v = v[v != 0]
    if not len(v):
        return 1.0
    ranks = np.rint(2 * stats.rankdata(abs(v))).astype(int)
    counts = [1]
    for rank in ranks:
        new = counts + [0] * rank
        for j, count in enumerate(counts):
            new[j + rank] += count
        counts = new
    observed = int(ranks[v > 0].sum())
    tail = min(observed, int(ranks.sum()) - observed)
    return min(1.0, 2 * sum(counts[: tail + 1]) / 2 ** len(v))


def conover(frame, ref):
    """Participant-blocked permutation Friedman test followed by Conover comparisons."""
    ranks = stats.rankdata(frame.to_numpy(), axis=1)
    n, k = ranks.shape
    sums = ranks.sum(axis=0)
    q, p = stats.friedmanchisquare(*frame.to_numpy().T)
    rng = np.random.default_rng(20261206)
    g = 0
    observed = sum((sums - n * (k + 1) / 2) ** 2)
    for j in range(0, 99999, 1000):
        length = min(1000, 99999 - j)
        order = rng.random((length, n, k)).argsort(axis=2)
        pr = np.take_along_axis(np.broadcast_to(ranks, (length, n, k)), order, axis=2)
        g += sum(((pr.sum(axis=1) - n * (k + 1) / 2) ** 2).sum(axis=1) >= observed - 1e-10)
    gate = (g + 1) / 100000
    residual = ranks - ranks.mean(axis=0) - (ranks.mean(axis=1) - ranks.mean())[:, None]
    df = (n - 1) * (k - 1)
    se = np.sqrt(2 * (residual**2).sum() / df / n)
    ix = frame.columns.get_loc(ref)
    rows = []
    for i, name in enumerate(frame.columns):
        if i == ix:
            continue
        gap = ranks[:, i].mean() - ranks[:, ix].mean()
        raw = np.nan
        if gate < 0.05:
            raw = 2 * stats.t.sf(abs(gap) / se, df) if se > 0 else float(gap == 0)
        rows.append(
            dict(
                method=name,
                reference=ref,
                Q=q,
                p_chisquare=p,
                p_permutation=gate,
                rank_gap=gap,
                p_conover=raw,
            )
        )
    result = pd.DataFrame(rows)
    result["Holm"] = holm(result.p_conover)
    return result


def comparisons(participants, output, benchmark=False):
    rows, post = [], []

    def contrast(dataset, panel, metric, column, reference, x, y, family, reverse=False):
        x = x.sort_index()
        y = y.sort_index()
        if not x.index.equals(y.index) or x.isna().any() or y.isna().any():
            raise ValueError("Incomplete participant pairing")
        diff = (y - x if reverse else x - y).to_numpy()
        low, high = interval(diff, 20261206)
        p = signed_rank(diff)
        if panel in ("Calibration", "Feedback") and dataset != "Thomas":
            nz = diff[abs(diff) > 1e-12]
            p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
        rows.append(
            dict(
                dataset=dataset,
                panel=panel,
                method=column,
                reference=reference,
                metric=metric,
                n=len(diff),
                gain=diff.mean(),
                low=low,
                high=high,
                p=p,
                positive_for=column if reverse else reference,
                family=family,
            )
        )

    for name, d in participants.groupby("dataset", sort=False):
        if benchmark:
            b = d[d.method != "RF+Utility"]
            for metric in ["MAE", "RMSE"]:
                m = b.pivot(index="subject", columns="method", values=metric)
                for k in m.columns.drop("FGASF"):
                    contrast(name, "Benchmark", metric, k, "FGASF", m[k], m.FGASF, "Benchmark")
                if name == "Thomas":
                    order = [
                        "FGASF",
                        "Threshold XGB",
                        "SVR",
                        "Prototype adapter",
                        "DANN+SupCon",
                        "Reconstruction TTA",
                        "Ridge adapter",
                        "RF-XGB adapter",
                        "FatigueNet adapter",
                        "Equal-weight XGB",
                    ]
                    post.append(conover(m[order], "FGASF").assign(panel="Benchmark", metric=metric))
            continue
        tables = {
            key: g.pivot(index="subject", columns="method", values="MAE")
            for key, g in d.groupby("table", sort=False)
        }
        for panel, m in tables.items():
            if panel == "Controls":
                continue
            if panel == "Stages":
                for i in range(2, 9):
                    k, r = f"S{i}", f"S{i - 1}"
                    contrast(name, panel, "MAE", k, r, m[k], m[r], "Stages", True)
            elif panel in ("Original", "Calibrated"):
                ref = "No calibration" if panel == "Original" else "Calibrated"
                for k in m:
                    contrast(name, panel, "MAE", k, ref, m[k], tables["Feedback"][ref], panel)
            else:
                ref = "Calibrated" if panel == "Feedback" else "Utility baseline"
                family = panel if name == "Yasar" else "External"
                if panel == "Feedback":
                    m = m.join(tables["Controls"])
                for k in m.columns.drop(ref):
                    contrast(
                        name, panel, "MAE", k, ref, m[k], m[ref], family, panel == "Calibration"
                    )
                if name == "Thomas":
                    post.append(
                        conover(
                            m[
                                [
                                    "No feedback",
                                    "No update",
                                    "No calibration",
                                    "Zero prior",
                                    "Calibrated",
                                ]
                            ],
                            ref,
                        ).assign(panel=panel, metric="MAE")
                    )
    results = pd.DataFrame(rows)
    results["Holm"] = np.nan
    if participants.dataset.nunique() != 3:
        print("Partial evaluation: cross-dataset Holm adjustments are omitted (blank).")
    for family, g in results.groupby("family"):
        # The fixed-full Yasar contrast also occurs in the fixed sensing panel.
        if family == "Stages":
            g = g[~((g.dataset == "Yasar") & (g.method == "S3"))]
        reserved = int(family == "Stages" and "Yasar" in set(g.dataset))
        size = len(g) + reserved
        if family in ("Stages", "External", "Benchmark") and participants.dataset.nunique() != 3:
            continue
        order = g.p.sort_values().index
        results.loc[order, "Holm"] = np.minimum(
            1, np.maximum.accumulate(g.p.loc[order].to_numpy() * (size - np.arange(len(g))))
        )
    if not benchmark and "Yasar" in set(participants.dataset):
        mask = (results.dataset == "Yasar") & (results.method == "S3")
        fixed = results[(results.panel == "Original") & (results.method == "EIP")]
        results.loc[mask, "Holm"] = fixed.Holm.iloc[0]

    def stars(p):
        return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

    results["stars"] = results.Holm.map(stars)
    if benchmark:
        results["paper_stars"] = results["stars"]
        if post:
            # Table 2 uses the adjusted Conover comparisons for the five Thomas participants.
            ranks = pd.concat(post).set_index(["metric", "method"]).Holm
            for i, row in results[results.dataset == "Thomas"].iterrows():
                results.at[i, "paper_stars"] = stars(ranks.loc[row.metric, row.method])
    name = "Benchmark" if benchmark else "Ablation"
    results.to_csv(output / (name + "_tests.csv"), index=False)
    if post:
        pd.concat(post, ignore_index=True).to_csv(output / (name + "_ranks.csv"), index=False)
    return results
