"""Evaluate comparators and plot the registered FGASF experiments."""

import argparse
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLBACKEND", "Agg")


def describe(domains, output):
    import pandas as pd
    from Dataset.data_provider import data
    from Core.Model import matrix

    rows = []
    for name in domains:
        a, d, s = data(name)
        groups = s["features"]
        context = matrix(d, s, groups["C"])[0].shape[1]
        dimensions = {
            k: len(groups[k]) - len(groups["C"]) if k in groups else 0 for k in ("E", "I", "P")
        }
        rows.append(
            dict(
                dataset=name,
                participants=d.subject.nunique(),
                scored=len({r["subject"] for r in a["reg"]}),
                endpoints=len(d),
                cycles=len(a["reg"]),
                tasks=d.groupby(["subject", s["task"]]).ngroups,
                configurations=len(a["action_names"]),
                context=context,
                sEMG=dimensions["E"],
                IMU=dimensions["I"],
                pulse=dimensions["P"],
            )
        )
    info = pd.DataFrame(rows)
    print(info.to_string(index=False))
    info.to_csv(output / "Datasets.csv", index=False)


def evaluate(domains, output, experiment):
    import numpy as np
    import pandas as pd
    from Dataset.data_provider import data
    from Evaluation import Ablation, Metrics
    from Core.Sensing import SEEDS
    from Core.Model import base_values

    bench, ablations, randoms = [], [], []
    all_tests = experiment == "all"
    source = output
    if not all_tests or len(domains) != 3:
        scope = domains[0] if len(domains) == 1 else "all"
        output = source / "Reports" / scope / experiment
        output.mkdir(parents=True, exist_ok=True)
        print("Saving partial evaluation to", output, flush=True)
    describe(domains, output)
    for name in domains:
        subdir = output / name
        subdir.mkdir(exist_ok=True)
        a, d, s = data(name)
        print(name, experiment, flush=True)
        if all_tests or experiment in ("ablation", "sensing", "figures", "timing"):
            a, controls = Ablation.cohort(name)
            Ablation.trajectories(a, output)
        if all_tests or experiment == "ablation":
            ablations.append(Ablation.ablation(a, controls, output, source))
        if all_tests or experiment == "sensing":
            Ablation.budgets(a, output)
            budgets = pd.read_csv(subdir / "Budget.csv", float_precision="round_trip")
            row = budgets[(budgets.cap == 1) & (budgets.method == "Utility baseline")]
            randoms.append(row.assign(n=len({c["subject"] for c in a["reg"]})))
            from Evaluation.Acquisition import strategies

            methods = strategies(a, output)
            print(Metrics.summary(methods).to_string(index=False))
        if all_tests or experiment == "timing":
            from Evaluation.Acquisition import profile

            timing = profile(a, output)
            timing.to_csv(subdir / "Cost.csv", index=False)
            print(timing.to_string(index=False))
        if all_tests or experiment in ("benchmark", "predictors", "figures"):
            from Evaluation.Predictors import MODELS, predictors

            only_rf = experiment == "benchmark"
            models = predictors(
                name,
                methods=["Random Forest"] if only_rf else None,
                output=None if only_rf else output,
            )
            if not only_rf:
                models.to_csv(subdir / "Predictors.csv", index=False)
                if all_tests:
                    models = pd.concat([models, methods], ignore_index=True)
                scores = Metrics.summary(models)
                if name == "Thomas":
                    order = [*MODELS, *scores.loc[~scores.method.isin(MODELS), "method"]]
                    scores = scores.set_index("method").reindex(order).reset_index()
                    scores["dataset"] = name
                scores.to_csv(subdir / "Models.csv", index=False)
        if all_tests or experiment == "benchmark":
            from Evaluation.Baselines import benchmark

            probe = np.empty(len(d))
            for subject in a["subjects"]:
                pool = sorted(set(a["subjects"]) - {subject})
                ids = d.loc[d.subject == subject, "row_id"]
                probe[ids] = base_values(name, pool)[ids, 0]
            results = benchmark(name, d, s, a["reg"], probe, output=output)
            results.to_csv(subdir / "Baselines.csv", index=False)
            results = results.groupby(["dataset", "method", "subject"], as_index=False)[
                ["MAE", "RMSE", "Load"]
            ].mean()
            ours = pd.read_csv(source / name / "Participants.csv", float_precision="round_trip")
            ours = ours[(ours.method == "FGASF") & (ours.seed == SEEDS[0])]
            # RF+Utility used a separate protocol, without a reported RMSE.
            rf = models[models.method == "Random Forest"].assign(method="RF+Utility", RMSE=np.nan)
            cols = ["dataset", "method", "subject", "MAE", "RMSE", "Load"]
            table = pd.concat([rf[cols], results, ours[cols]], ignore_index=True)
            table.to_csv(subdir / "Benchmark.csv", index=False)
            table.groupby("method", sort=False)[cols[3:]].mean().to_csv(subdir / "Main.csv")
            bench.append(table)
        if all_tests or experiment == "feedback":
            from Evaluation.Baselines import feedback

            f = feedback(name, output=output)
            avg = f.groupby("subject")[["context", "history"]].mean().mean()
            print(name, "future MAE ratio", avg.context / avg.history)
            avg.to_frame("MAE").to_csv(subdir / "History.csv")
    if bench:
        Metrics.comparisons(pd.concat(bench, ignore_index=True), output, benchmark=True)
    if ablations:
        Metrics.comparisons(pd.concat(ablations, ignore_index=True), output)
    if randoms:
        df = pd.concat(randoms, ignore_index=True)
        cols = ["dataset", "n", "MAE", "Random", "Load", "Gain", "low", "high", "p"]
        df[cols].to_csv(output / "Replication.csv", index=False)
    if all_tests or experiment == "figures":
        from Evaluation.Plot import plot

        plot(domains, output)
    if all_tests or experiment in ("sensitivity", "energy", "figures"):
        from Evaluation.Sensitivity import evaluate as sensitivity

        sensitivity(domains, output, "all" if experiment == "figures" else experiment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["Yasar", "SWIFTIES", "Thomas", "all"], default="all")
    parser.add_argument(
        "--experiment",
        choices=[
            "all",
            "datasets",
            "benchmark",
            "ablation",
            "sensing",
            "timing",
            "feedback",
            "predictors",
            "figures",
            "sensitivity",
            "energy",
        ],
        default="all",
    )
    parser.add_argument("--output_dir", type=Path, default=Path("Results"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["FGASF_OUTPUT"] = str(output)
    os.environ.setdefault("MPLCONFIGDIR", str(output / "Fonts"))
    domains = ["Yasar", "SWIFTIES", "Thomas"] if args.dataset == "all" else [args.dataset]
    if args.experiment in ("all", "ablation", "benchmark"):
        from Core.Model import signature

        for domain in domains:
            folder = output / domain
            stamp = folder / "Training.sha256"
            if (not all((folder / k).is_file() for k in ("Participants.csv", "Predictions.csv"))
                    or not stamp.is_file()
                    or stamp.read_text(encoding="ascii") != signature(domain, "Training")):
                raise SystemExit(
                    f"Run main_fgasf.py for {domain} first. For incompatible results, "
                    "use a new --output_dir for both commands."
                )
    evaluate(domains, output, args.experiment)


if __name__ == "__main__":
    main()
