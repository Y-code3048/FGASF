"""Endpoint trajectories and RPE-band agreement before terminal combination."""

from itertools import groupby
from string import ascii_lowercase

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr


# Complete illustrative tasks in the manuscript. They were chosen for clear
# configuration changes and a large error reduction, not for population inference.
CASES = {
    "Yasar": ("Subject_20", "task1_35i"),
    "SWIFTIES": ("Sub16", "DyEl45"),
    "Thomas": ("A321", "A321_5_5"),
}
METHODS = (
    "Context",
    "Fixed full sensing",
    "Random Forest",
    "Transformer",
    "FMUA-Net",
    "XGBoost+CNN",
    "MOMENT-XGBoost",
    "Utility baseline",
    "Meta-XGB",
)
TRACES = (*METHODS[:3], METHODS[-1])
TITLES = ("Context", "Fixed full sensing", "RF+Utility", "Meta-XGB")
BLUE, RED, GREEN = "#e7eef6", "#f14040", "#063000"
POSITIVE, NEGATIVE = "#f6d5d5", "#dce7d8"


def load_data(domain, output):
    tables = [
        pd.read_csv(output / f"{domain}_{kind}.csv", float_precision="round_trip")
        for kind in ("replay", "predictors")
    ]
    frame = pd.concat(tables, ignore_index=True)
    frame = frame[frame.method.isin(METHODS)].copy()
    if set(frame.method) != set(METHODS) or frame.duplicated(["row_id", "method"]).any():
        raise ValueError(f"{domain}: expected one record per method and endpoint")
    keys = ["subject", "task", "clock", "target"]
    if frame.groupby("row_id")[keys].nunique().ne(1).any().any():
        raise ValueError(f"{domain}: inconsistent endpoint metadata")
    return frame


def bands(domain):
    if domain == "Yasar":
        return [8.5, 11.5, 14.5, 17.5], [f"{v}–{v + 2}" for v in range(6, 19, 3)]
    bounds = np.linspace(6, 20, 7) if domain == "SWIFTIES" else np.linspace(1, 10, 5)
    labels = [f"[{a:.1f}, {b:.1f})" for a, b in zip(bounds, bounds[1:])]
    labels[-1] = labels[-1][:-1] + "]"
    return bounds[1:-1], labels


def agreement(domain, frame):
    """Condition within participant, then average only over supporting participants."""
    edges, labels = bands(domain)
    n = len(labels)
    valid = frame[np.isfinite(frame.prediction)]
    common = valid.groupby("row_id").method.nunique()
    valid = valid[valid.row_id.isin(common.index[common.eq(len(METHODS))])]
    if valid.empty:
        raise ValueError("No common endpoints across methods")
    metrics, probabilities = [], []
    for method in METHODS:
        f = valid[valid.method == method].sort_values("row_id")
        y, p = f.target.to_numpy(float), f.prediction.to_numpy(float)
        counts = np.zeros((f.subject.nunique(), n, n))
        people = pd.factorize(f.subject, sort=True)[0]
        obs = np.searchsorted(edges, y, side="right")
        pred = np.searchsorted(edges, p, side="right")
        np.add.at(counts, (people, obs, pred), 1)
        totals = counts.sum(axis=2, keepdims=True)
        support = (totals > 0).sum(axis=0)
        total = (counts / np.maximum(totals, 1)).sum(axis=0)
        prob = np.divide(total, support, where=support > 0, out=np.full_like(total, np.nan))
        for i, j in np.ndindex(n, n):
            probabilities.append((method, i + 1, j + 1, support[i, 0], prob[i, j]))
        # The continuous scores use raw predictions without binning or clipping.
        mae = f.assign(error=abs(y - p)).groupby("subject").error.mean().mean()
        rmse = np.sqrt(np.mean((y - p) ** 2))
        ccc = (
            2
            * np.mean((p - p.mean()) * (y - y.mean()))
            / (p.var() + y.var() + (p.mean() - y.mean()) ** 2)
        )
        metrics.append((method, len(y), len(counts), mae, rmse, ccc, spearmanr(y, p).statistic))
    scores = pd.DataFrame(metrics, columns=["method", "n", "subjects", "MAE", "RMSE", "CCC", "rho"])
    cells = pd.DataFrame(probabilities, columns=["method", "observed", "predicted", "support", "p"])
    return scores, cells


def plot_bands(domain, scores, cells, output):
    _, labels = bands(domain)
    fixed = "Fixed EIP" if domain == "Yasar" else "Fixed EI"
    baseline = "Utility baseline" if domain == "Thomas" else "Original Utility"
    titles = (
        "Context",
        fixed,
        "RF+Utility",
        "Transformer",
        "FMUA-Net",
        "XGB+CNN",
        "MOMENT-XGB",
        baseline,
        "Meta-XGB",
    )
    colors = LinearSegmentedColormap.from_list("RPE", ["white", "#45a9b7"])
    figure = 5 + list(CASES).index(domain)
    fig = plt.figure(figsize=(11.4, 3.75))
    # The published square panels use the same band span on both axes.
    active = cells.loc[cells.p > 0, "predicted"]
    ticks = np.arange(active.min(), active.max() + 1)
    values = scores[["MAE", "RMSE", "CCC", "rho"]].to_numpy()
    best = np.r_[values[:, :2].min(0), values[:, 2:].max(0)]
    for i, method in enumerate(METHODS):
        x, y0 = 0.036 + (i % 5) * 0.199, 0.574 - (i // 5) * 0.492
        ax = fig.add_axes([x, y0, 0.109, 0.331])
        grid = cells[cells.method == method].pivot(
            index="predicted", columns="observed", values="p"
        )
        v = grid.loc[ticks, ticks].to_numpy()
        ax.pcolormesh(v, vmin=0, vmax=1, cmap=colors, edgecolors="white", linewidth=0.27)
        ax.set_aspect("equal")
        pos = np.arange(len(ticks)) + 0.5
        for set_ticks in (ax.set_xticks, ax.set_yticks):
            set_ticks(pos, [f"B{k}" for k in ticks])
        ax.tick_params(length=0, labelsize=6.8, pad=1.6)
        ax.set_xlabel("Observed RPE band", fontsize=7.4, labelpad=1.1)
        ax.set_ylabel("Predicted RPE band", fontsize=7.4, labelpad=1.1)
        ax.set_title(f"({ascii_lowercase[i]}) {titles[i]}", fontsize=8.6, pad=4)
        for (row, col), value in np.ndenumerate(v):
            if np.isfinite(value):
                ax.text(
                    col + 0.5,
                    row + 0.5,
                    "0" if value == 0 else f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=min(9.4, 38 / len(ticks)),
                    color="white" if value > 0.72 else "black",
                )
        side = fig.add_axes([x + 0.112, y0 + 0.04, 0.052, 0.251], facecolor="#e5eff8")
        side.set_xticks([])
        side.set_yticks([])
        for spine in side.spines.values():
            spine.set_visible(False)
        for j, label in enumerate(("MAE", "RMSE", "CCC", "ρ")):
            value = values[i, j]
            weight = "bold" if abs(value - best[j]) < 1e-12 else "normal"
            side.text(
                0.04,
                0.917 - j * 0.277,
                f"{label} = {value:.3f}",
                fontsize=6.4,
                va="center",
                fontweight=weight,
            )
    key = fig.add_axes([0.833, 0.073, 0.116, 0.355])
    key.set_xticks([])
    key.set_yticks([])
    key.set_title(domain + (" CR10 bands" if domain == "Thomas" else " RPE bands"), fontsize=8.6)
    for i, label in enumerate(labels):
        key.text(
            0.045, 1 - (i + 0.5) / len(labels), f"B{i + 1}: {label}", va="center", fontsize=8.3
        )
    fig.savefig(output / f"Figure{figure}.pdf", bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


def error_curve(x, error):
    """Insert exact zero crossings before integrating a piecewise-linear error."""
    if len(x) < 2 or np.any(np.diff(x) <= 0) or not np.isfinite(error).all():
        raise ValueError("Expected a complete, ordered trajectory")
    changes = np.flatnonzero(error[:-1] * error[1:] < 0)
    intersections = x[changes] - error[changes] * np.diff(x)[changes] / np.diff(error)[changes]
    times = np.insert(x.astype(float), changes + 1, intersections)
    values = np.insert(error, changes + 1, 0.0)
    return times, values, np.trapezoid(abs(values), times)


def example(domain, frame):
    subject, task = CASES[domain]
    f = frame[(frame.subject == subject) & (frame.task == task) & frame.method.isin(TRACES)]
    series = [f[f.method == m].sort_values("clock").set_index("row_id") for m in TRACES]
    if any(not g.index.equals(series[0].index) for g in series):
        raise ValueError("Incomplete trajectory for the selected task")
    x = series[0].clock.to_numpy(float)
    if len(x) < 2 or np.diff(x).max() > (1 if domain == "Thomas" else 10):
        raise ValueError("Missing time steps inside the selected task")
    probe = series[-1].probe.dropna().astype(int)
    times = series[0].clock.loc[probe.unique()].to_numpy()
    if not (probe.map(series[0].clock) < series[0].clock.loc[probe.index]).all():
        raise ValueError("An assigned action must precede its future endpoints")
    rows = []
    for method, g in zip(TRACES, series):
        choices = g.action.loc[probe.index].groupby(probe, sort=False)
        if choices.nunique().ne(1).any():
            raise ValueError("Action changed inside a committed interval")
        sequence = choices.first().tolist()
        _, _, area = error_curve(x, (g.prediction - g.target).to_numpy())
        rows.append(
            dict(
                dataset=domain,
                subject=subject,
                task=task,
                method=method,
                n=len(x),
                start=x[0],
                end=x[-1],
                actions=" ".join(sequence),
                area=area,
            )
        )
    return series, probe.index, times, pd.DataFrame(rows)


def trajectories(rows, output):
    n = len(rows)
    fig = plt.figure(figsize=(10.6, 2.88 * n + 1.12))
    grid = fig.add_gridspec(
        n,
        4,
        left=0.076,
        right=0.989,
        top=1 - 0.49 / (2.88 * n + 1.12),
        bottom=0.91 / (2.88 * n + 1.12),
        wspace=0.073,
        hspace=0.33,
    )
    tables = []
    for r, (domain, data) in enumerate(rows.items()):
        index = list(CASES).index(domain)
        series, assigned, times, info = example(domain, data)
        tables.append(info)
        sensors = "EIP" if domain == "Yasar" else "EI"
        for c, g in enumerate(series):
            slot = grid[r, c].subgridspec(3, 1, height_ratios=[2.35, 1.18, 1], hspace=0.25)
            ax, err, cfg = [fig.add_subplot(slot[i]) for i in range(3)]
            if r == 0:
                ax.set_title(TITLES[c], pad=21, fontsize=11.7, fontweight="bold")
            changes = [v for v, _ in groupby(info.actions.iloc[c].split())]
            ax.text(
                0.54,
                1.045,
                " → ".join(changes),
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=9.5 if len(changes) < 6 else 8.7,
                color="#284b63",
                fontstyle="italic",
            )
            ax.text(
                0,
                1.045,
                f"({ascii_lowercase[4 * index + c]})",
                transform=ax.transAxes,
                va="bottom",
                fontsize=9.3,
                fontweight="bold",
            )
            x, y, p = (g[k].to_numpy(float) for k in ("clock", "target", "prediction"))
            half = 0.018 * np.ptp(x)
            for t in times:
                ax.axvspan(t - half, t + half, color=BLUE, linewidth=0)
            ax.step(x, y, where="post", color=GREEN, marker="o", markersize=2.5, lw=0.9)
            ax.plot(x, p, color=RED, lw=1.0)
            ax.set_ylim((0.55, 8.55) if index == 2 else (10.45, 21.55))
            ax.set_yticks([2, 4, 6, 8] if index == 2 else [12, 16, 20])
            xi, e, area = error_curve(x, p - y)
            err.fill_between(xi, 0, e, where=e >= 0, color=POSITIVE)
            err.fill_between(xi, 0, e, where=e <= 0, color=NEGATIVE)
            err.axhline(0, color=".4", lw=0.55, ls=":")
            err.plot(xi, e, color="black", lw=0.8)
            limit = (4, 3, 4)[index]
            err.set_ylim(min(e.min() - 0.25, -1.28 * limit), max(e.max() + 0.25, 1.28 * limit))
            err.set_yticks([-limit, 0, limit])
            err.text(
                0.03,
                0.835 if index == 2 else 0.16,
                f"Area = {area:.2f}",
                va="center",
                transform=err.transAxes,
                fontsize=9.2,
                fontweight="bold" if area == info.area.min() else "normal",
            )
            cfg.set_ylim(len(sensors) - 0.5, -0.5)
            cfg.set_yticks(range(len(sensors)), list(sensors))
            for j, label in enumerate(sensors):
                cfg.axhline(j, lw=0.4, color="#d6dcdf")
                active = [label in a for a in g.loc[assigned].action]
                cfg.scatter(
                    g.loc[assigned].clock,
                    [j] * len(active),
                    marker="s",
                    s=8,
                    facecolors=np.where(active, "black", "white"),
                    edgecolors=np.where(active, "black", "#89959f"),
                    lw=0.5,
                    zorder=3,
                )
            for axis in (ax, err, cfg):
                axis.set_xlim(x[0] - 0.045 * np.ptp(x), x[-1] + 0.045 * np.ptp(x))
                axis.tick_params(direction="in", labelsize=7.5, labelleft=c == 0, length=2)
                axis.set_xticks([])
            if index == 2:
                cfg.set_xticks(np.unique(np.r_[x[::3], x[-1]]))
                cfg.set_xlabel("Repetition", labelpad=1, fontsize=8)
            else:
                ax.set_xticks(np.arange(x[0], x[-1] + 1, 20))
                ax.tick_params(axis="x", pad=1)
            if c == 0:
                ax.text(
                    -0.29,
                    1.045,
                    f"DB{index + 1}",
                    transform=ax.transAxes,
                    fontsize=10.5,
                    va="bottom",
                    fontweight="bold",
                    color="#21384b",
                )
                ax.set_ylabel("Borg CR10" if index == 2 else "Borg RPE", fontsize=9)
                if index != 2:
                    ax.text(-0.29, -0.08, "Time (s)", transform=ax.transAxes, fontsize=7.6)
                err.set_ylabel("Error", fontsize=8.4)
    handles = [
        Line2D([], [], color=GREEN, lw=1, marker="o", markersize=3, label="Observed RPE"),
        Patch(color=POSITIVE, label="Positive error"),
        Line2D([], [], color=RED, lw=1, label="Predicted RPE"),
        Patch(color=NEGATIVE, label="Negative error"),
        Line2D([], [], color="black", lw=0.8, label="Error = predicted − observed"),
        Line2D([], [], ls="", color="black", marker="s", markersize=3, label="Assigned: selected"),
        Patch(color=BLUE, label="Decision point"),
        Line2D(
            [],
            [],
            ls="",
            color="#89959f",
            marker="s",
            markerfacecolor="white",
            markersize=3,
            label="Assigned: unselected",
        ),
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        loc="lower center",
        frameon=False,
        fontsize=8.6,
        bbox_to_anchor=(0.53, 0.19 / (2.88 * n + 1.12)),
    )
    fig.text(
        0.53,
        0.085 / (2.88 * n + 1.12),
        "Blank space indicates no recorded future assignment",
        fontsize=8.4,
        ha="center",
    )
    fig.savefig(output / "Figure4.pdf", bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)
    pd.concat(tables, ignore_index=True).to_csv(output / "Areas.csv", index=False)


def plot(domains, output):
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "axes.linewidth": 0.55,
        }
    ):
        rows = {}
        for domain in CASES:
            if domain not in domains:
                continue
            frame = load_data(domain, output)
            scores, cells = agreement(domain, frame)
            scores.to_csv(output / f"{domain}_agreement.csv", index=False)
            cells.to_csv(output / f"{domain}_bands.csv", index=False)
            plot_bands(domain, scores, cells, output)
            rows[domain] = frame
        if rows:
            trajectories(rows, output)
