"""Grouped inner validation, serial endpoint latency and modeled sensor power."""

from time import perf_counter_ns

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from Core.Model import base_values, matrix, predict_matrix, train
from Core.Sensing import select_action
from Dataset.data_provider import DATASETS, data

DEPTHS = (2, 3, 4, 5, 6)
TREES = (50, 100, 200, 300, 400, 500)
PREFIXES = (1, 5, 10, 20, 50, 100, 300)


def latency(rows, spec, params):
    """Time one stored endpoint, including the fitted context transformation."""
    cols = spec["features"][spec["acts"][-1]]
    X, ct = matrix(rows, spec, cols)
    model = XGBRegressor(**dict(params, n_estimators=300))
    model.fit(X, rows[spec["target"]].to_numpy(float))
    endpoint = rows.iloc[[0]]
    for n in PREFIXES:
        samples = []
        for rep in range(35):
            start = perf_counter_ns()
            x = predict_matrix(endpoint, cols, ct)
            model.predict(x, iteration_range=(0, n))
            elapsed = (perf_counter_ns() - start) / 1e6
            if rep >= 5:
                samples.append(elapsed)
        yield n, samples


def validation(rows, spec, params):
    """Compare tree prefixes on held-out inner participants only."""
    y = rows[spec["target"]].to_numpy(float)
    full = spec["acts"][-1]
    splits = GroupKFold(min(5, rows.subject.nunique()))
    pred = {}
    for fold, (fit, valid) in enumerate(splits.split(rows, groups=rows.subject)):
        for action in spec["acts"]:
            cols = spec["features"][action]
            X, ct = matrix(rows.iloc[fit], spec, cols)
            xv = predict_matrix(rows.iloc[valid], cols, ct)
            current = params[action]
            native = current["max_depth"]
            for depth in DEPTHS if action == full else [native]:
                n = 500 if action == full else 300
                config = dict(current, n_estimators=n, max_depth=depth)
                model = XGBRegressor(**config).fit(X, y[fit])
                counts = set(TREES) if action == full else set()
                if depth == native:
                    counts.update(PREFIXES)
                for count in sorted(counts):
                    key = (action, depth, count)
                    pred.setdefault(key, np.empty(len(rows)))[valid] = model.predict(
                        xv, iteration_range=(0, count)
                    )
                # Verify that prefix predictions match an independently fitted short ensemble.
                if fold == 0 and (action != full or depth == DEPTHS[0]):
                    size = 100 if action == full else 10
                    short = XGBRegressor(**dict(config, n_estimators=size)).fit(X, y[fit])
                    np.testing.assert_array_equal(
                        short.predict(xv), pred[action, depth, size][valid]
                    )
    for (action, depth, n), values in pred.items():
        errors = pd.Series(np.abs(values - y))
        mae = errors.groupby(rows.subject.to_numpy()).mean().mean()
        if action == full and n in TREES:
            yield "Surface", action, depth, n, mae
        if depth == params[action]["max_depth"] and n in PREFIXES:
            yield "Trees", action, depth, n, mae


def sensitivity(domain):
    a, df, spec = data(domain)
    threads = 1 if domain == "Thomas" else 2
    scores, timings = [], []
    for held in a["subjects"]:
        rows = df[df.subject != held]
        pool = sorted(rows.subject.unique())
        choices = train(domain, pool, return_grid=True)
        params = {
            k: dict(spec["grid"][v], random_state=spec["seed"], n_jobs=threads)
            for k, v in choices.items()
        }
        with threadpool_limits(limits=threads, user_api="openmp"):
            for study, action, depth, n, mae in validation(rows, spec, params):
                scores.append((domain, held, study, action, depth, n, mae, choices[action]))
            for n, samples in latency(rows, spec, params[spec["acts"][-1]]):
                timings.extend(
                    (domain, held, n, i, t, rows.row_id.iloc[0], threads)
                    for i, t in enumerate(samples, 1)
                )
    scores = pd.DataFrame(
        scores, columns=["dataset", "fold", "study", "action", "depth", "trees", "mae", "grid"]
    )
    timings = pd.DataFrame(
        timings, columns=["dataset", "fold", "trees", "repeat", "ms", "input_row", "threads"]
    )
    return scores, timings


def energy(domain):
    """Estimate nominal power from participant-balanced probe decisions."""
    power = {"E": 240.0, "I": 90.0, "P": 7.0}
    baseline, battery = 25.0, 1665.0
    a, _, spec = data(domain)
    fractions = []
    for subject in a["subjects"]:
        cycles = [c for c in a["reg"] if c["subject"] == subject]
        if not cycles:
            continue
        pred = base_values(domain, sorted(set(a["subjects"]) - {subject}))
        chosen = [
            select_action(a["target"][i], pred[i], a["costs"]) for i in (c["probe"] for c in cycles)
        ]
        fractions.append(np.bincount(chosen, minlength=len(spec["acts"])) / len(chosen))
    rates = np.mean(fractions, axis=0)
    actions = spec["acts"]
    paths = [("B", "Baseline", "Baseline", "Used", baseline)]
    for group in actions[-1]:
        p = power[group] / 3
        paths.append((group, "Probe", "Probe", "Used", p))
        for action, freq in zip(actions, rates):
            dest = "Used" if group in action else "Avoided"
            paths.append((group, "Future", action, dest, 2 * p * freq))
    flows = pd.DataFrame(paths, columns=["group", "role", "schedule", "destination", "mW"])
    flows["dataset"] = domain
    full = baseline + sum(power[g] for g in actions[-1])
    np.testing.assert_allclose(flows.mW.sum(), full, rtol=0, atol=1e-10)
    used = flows.loc[flows.destination == "Used", "mW"].sum()
    summary = dict(
        dataset=domain,
        participants=len(fractions),
        load=rates @ a["costs"],
        full_mW=full,
        power_mW=used,
        saving_pct=100 * (1 - used / full),
        full_hours=battery / full,
        hours=battery / used,
    )
    summary.update(zip(actions, rates))
    return flows, summary


def title(domain):
    i = list(DATASETS).index(domain)
    return f"({chr(97 + i)}) DB{i + 1} ({domain})"


def plot_trees(domains, scores, timings, output):
    cmap = LinearSegmentedColormap.from_list("mae", ["#1e6fdc", "white", "#ef4444"])
    fig, axes = plt.subplots(1, len(domains), figsize=(4 * len(domains), 3.6), layout="constrained")
    for ax, domain in zip(np.atleast_1d(axes), domains):
        z = scores[(scores.dataset == domain) & (scores.study == "Surface")]
        z = z.pivot_table(index="depth", columns="trees", values="mae")
        levels = np.linspace(z.values.min(), z.values.max(), 49)
        contour = ax.contourf(TREES, DEPTHS, z, levels=levels, cmap=cmap)
        ax.contour(TREES, DEPTHS, z, levels=levels[::6], colors="black", linewidths=0.6)
        fig.colorbar(contour, ax=ax, ticks=levels[::6])
        ax.set(
            title=title(domain),
            xlabel="Number of boosting trees",
            ylabel="Maximum tree depth",
            xticks=TREES,
            yticks=DEPTHS,
        )
    fig.savefig(output / "Figure8.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(domains), figsize=(4.5 * len(domains), 4), layout="constrained")
    for ax, domain in zip(np.atleast_1d(axes), domains):
        z = scores[(scores.dataset == domain) & (scores.study == "Trees")]
        full = data(domain)[2]["acts"][-1]
        x = np.arange(len(PREFIXES))
        groups = (["C"], list(full), [full])
        labels = ("Context", "Single phys.", "Full phys.")
        lines = []
        for group, marker, label in zip(groups, "so^", labels):
            y = z[z.action.isin(group)].groupby("trees").mae.mean()
            lines += ax.plot(
                x, y.loc[list(PREFIXES)], "--", marker=marker, lw=1, label=label, c="#176bea"
            )
        timing = timings[timings.dataset == domain]
        medians = timing.groupby(["trees", "fold"]).ms.median().groupby("trees").median()
        right = ax.twinx()
        lines += right.plot(x, medians.loc[list(PREFIXES)], "-s", lw=1, label="Time", c="#ff964f")
        right.set_ylabel("Time (ms)")
        ax.set(title=title(domain), xlabel="Number of boosting trees", ylabel="Validation MAE")
        ax.set_xticks(x, PREFIXES)
        ax.legend(handles=lines, fontsize=8, loc="upper right")
    fig.savefig(output / "Figure9.pdf")
    plt.close(fig)


@plt.rc_context(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8,
        "pdf.fonttype": 42,
    }
)
def plot_energy(domains, flows, output):
    """Display each node as a share of that cohort's full-sensing power."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    colors = dict(
        B="#8090A7",
        C="#636363",
        E="#2166AC",
        I="#4DAC26",
        P="#F1A340",
        EI="#762A83",
        EIP="#762A83",
        Baseline="#8090A7",
        Probe="#B2D8E8",
        Future="#F4BF91",
        Used="#30506E",
        Avoided="#D6604D",
    )
    # The three original panels occupy 180 x 173 mm. Keep the power scale
    # and the space for the two legends when plotting a subset of cohorts.
    height = 173 / 25.4
    panel = height * 0.80 / (3 + 2 * 0.39)
    page = height + (len(domains) - 3) * panel * 1.39
    fig, axes = plt.subplots(len(domains), 1, figsize=(180 / 25.4, page))
    fig.subplots_adjust(
        left=0.085, right=0.98, top=1 - 0.08 * height / page, bottom=0.12 * height / page, hspace=0.39
    )
    # Node width and label spacing are specified in print points.
    font = FontProperties(weight="bold", size=7)
    widest = TextToPath().get_text_width_height_descent("100.00%", font, False)[0]
    x_per_pt = 1.06 / (fig.get_figwidth() * 0.895 * 72)
    half = max(13.8, widest / 2 + 0.6) * x_per_pt
    scale = panel * 72 / 438
    for ax, domain in zip(np.atleast_1d(axes), domains):
        rows = flows[flows.dataset == domain]
        xs = [0, 0.30, 0.65, 1.0]
        actions = data(domain)[2]["acts"]
        columns = dict(
            group=["B", *actions[-1]],
            role=["Baseline", "Probe", "Future"],
            schedule=["Baseline", "Probe", *actions],
            destination=["Used", "Avoided"],
        )
        full = rows.mW.sum()
        offsets = []
        nodes = []
        backgrounds = ["#EDF3FB", "#EAF6F1", "#FFF7E9", "#F9EBF1"]
        for x, (field, names), bg in zip(xs, columns.items(), backgrounds):
            ax.add_patch(Rectangle((x - 0.023, 0), 0.046, 438, color=bg, lw=0))
            total = rows.groupby(field).mW.sum()
            y = (438 - total.sum() - 9 * (len(names) - 1)) / 2
            positions = {}
            nodes.append([])
            for name in names:
                positions[name] = y
                width = total.get(name, 0.0)
                nodes[-1].append((name, y, width))
                y += width + 9
            offsets.append(positions)
        fields = list(columns)
        for k, (first, second) in enumerate(zip(fields, fields[1:])):
            left, right = offsets[k].copy(), offsets[k + 1].copy()
            keys = list(dict.fromkeys([first, second, "group"]))
            for r in rows.groupby(keys, sort=False).mW.sum().reset_index().to_dict("records"):
                src, dst, w = r[first], r[second], r["mW"]
                if w <= 0:
                    continue
                x, z = xs[k] + 0.011, xs[k + 1] - 0.011
                a, b = left[src], right[dst]
                h = (z - x) * 0.45
                points = [
                    (x, a),
                    (x + h, a),
                    (z - h, b),
                    (z, b),
                    (z, b + w),
                    (z - h, b + w),
                    (x + h, a + w),
                    (x, a + w),
                    (x, a),
                ]
                ax.add_patch(
                    PathPatch(
                        Path(points, [1, 4, 4, 4, 2, 4, 4, 4, 79]),
                        facecolor=colors[r["group"]],
                        edgecolor="none",
                        alpha=0.37 if dst == "Avoided" else 0.6,
                    )
                )
                left[src] += w
                right[dst] += w
        # Place labels outside very thin nodes. Work upwards so consecutive
        # rare actions cannot overlap each other or the captions below.
        for x, column in zip(xs, nodes):
            limit = 438 * scale - 4
            for name, y, width in reversed(column):
                ax.add_patch(
                    Rectangle(
                        (x - half, y), 2 * half, width,
                        facecolor=colors[name], edgecolor="white", lw=0.35,
                    )
                )
                center = y + width / 2
                label = f"{width / full:.2%}"
                if width * scale < 5.5:
                    side = -1 if x == 1 else 1
                    y_text = min(center * scale, limit)
                    limit = y_text - 8.5
                    edge = x + side * half
                    leader = 2 if y_text == center * scale else 6
                    ax.plot(
                        [edge, edge + side * leader * x_per_pt], [center, y_text / scale],
                        color="0.35", lw=0.35, clip_on=False, solid_capstyle="butt",
                    )
                    ax.annotate(
                        label, (edge, y_text / scale), textcoords="offset points",
                        xytext=(side * (leader + 1), -0.32 * 6.7),
                        ha="right" if side < 0 else "left", weight="bold",
                        fontsize=6.7, bbox=dict(fc="white", ec="none", pad=0.8),
                    )
                else:
                    size = 6.15 if width * scale < 7.5 else 7
                    dark = name in ("E", "C", "EI", "EIP", "Used", "Avoided")
                    ax.annotate(
                        label, (x, center), xytext=(0, -0.32 * size), textcoords="offset points",
                        ha="center", weight="bold", fontsize=size, color="white" if dark else "black",
                    )
        ax.set(xlim=(-0.03, 1.03), ylim=(438, 0), yticks=[])
        ax.set_ylabel(domain, fontsize=9, weight="bold", labelpad=9)
        ax.set_xticks(
            xs, ["Full-sensing\nenvelope", "Accounting\nrole", "Recorded\nschedule", "Used /\navoided"]
        )
        ax.tick_params(length=0, pad=3)
        ax.spines[:].set_visible(False)
    groups = ["B", "E", "I", "P", "C", "EI"]
    labels = ["Baseline", "sEMG / E", "IMU / I", "PPG / P", "Context / C", "All groups"]
    fig.legend(
        handles=[Patch(color=colors[g], label=label) for g, label in zip(groups, labels)],
        loc="upper center", bbox_to_anchor=(0.5, 1 - 0.008 * height / page), ncol=3, frameon=False,
    )
    roles = ["Probe", "Future", "Used", "Avoided"]
    labels = [
        "Mandatory probe", "Scheduled future interval", "Consumed scenario power", "Avoided vs full sensing"
    ]
    fig.legend(
        handles=[Patch(color=colors[g], label=label) for g, label in zip(roles, labels)],
        loc="lower center", bbox_to_anchor=(0.5, 0.006 * height / page), ncol=2, frameon=False,
    )
    fig.savefig(output / "Figure10.pdf")
    plt.close(fig)


@plt.rc_context(
    {
        "font.family": "serif",
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "pdf.fonttype": 42,
    }
)
def evaluate(domains, output, experiment):
    folder = output / "Sensitivity"
    folder.mkdir(parents=True, exist_ok=True)
    if experiment in ("sensitivity", "all"):
        scores, timings = (
            pd.concat(parts, ignore_index=True) for parts in zip(*(sensitivity(d) for d in domains))
        )
        scores.to_csv(folder / "Validation.csv", index=False)
        timings.to_csv(folder / "Latency.csv", index=False)
        plot_trees(domains, scores, timings, output)
    if experiment in ("energy", "all"):
        tables, stats = zip(*(energy(d) for d in domains))
        flows = pd.concat(tables, ignore_index=True)
        flows.to_csv(folder / "Flows.csv", index=False)
        pd.DataFrame(stats).to_csv(folder / "Energy.csv", index=False)
        plot_energy(domains, flows, output)
