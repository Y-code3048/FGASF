"""Leave one participant out and evaluate the frozen combiner."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from time import perf_counter

import pandas as pd

from Core import Combination, Library, Model
from Core.Sensing import ROOT, SEEDS, prior
from Dataset.data_provider import data, folds
from Evaluation.Metrics import evaluate, summary


def pools(domain, subjects):
    """Collect shared teacher fits once, across all requested outer folds."""
    learners, bases = set(), set()
    for fold in folds(domain):
        if fold["outer"] not in subjects:
            continue
        groups = [set(p["validation_subjects"]) for p in fold["inner_plans"]]
        outer = set.union(*groups)
        for depth in range(3):
            for omitted in combinations(groups, depth):
                pool = tuple(sorted(outer.difference(*omitted)))
                learners.add(pool)
                for valid in Library.groups_for(domain, pool):
                    bases.add(tuple(sorted(set(pool) - set(valid))))
    return sorted(bases | learners, key=lambda x: (-len(x), x)), sorted(
        learners, key=lambda x: (len(x), x)
    )


def prepare(task):
    domain, pool, stage = task
    if stage == "Base":
        Model.train(domain, pool)
    elif stage == "Heads":
        prior(domain, pool)
    else:
        for variant in Combination.VARIANTS["Full"]:
            Library.fit(domain, pool, variant)


def train(domain, fold=None, jobs=1):
    start = perf_counter()
    a, _, _ = data(domain)
    subjects = a["subjects"].tolist()
    if fold and fold not in subjects:
        raise ValueError(f"Unknown participant {fold}. Choose from {subjects}")
    selected = [fold] if fold else subjects
    out = ROOT / domain
    if fold:
        out = out / fold
    stamp = out / "Training.sha256"
    if (out / "Predictions.csv").exists() or (out / "Participants.csv").exists():
        if not stamp.is_file() or stamp.read_text(encoding="ascii") != Model.signature(domain, "Training"):
            raise ValueError(f"Incompatible {domain} results. Use a new --output_dir.")
    out.mkdir(exist_ok=True, parents=True)
    if jobs > 1:
        bases, learners = pools(domain, selected)
        with ProcessPoolExecutor(jobs) as executor:
            for name, groups in [("Base", bases), ("Heads", bases), ("Library", learners)]:
                tasks = ((domain, g, name) for g in groups)
                for i, _ in enumerate(executor.map(prepare, tasks), 1):
                    if i == len(groups) or i % 25 == 0:
                        print(domain, name, i, "/", len(groups), flush=True)
    predictions, selections = [], []
    for subject in selected:
        pool = tuple(s for s in subjects if s != subject)
        print(domain, subject, "training", flush=True)
        bundle = Combination.train(domain, pool)
        frame = Combination.predict(bundle, (subject,))
        selections.extend(
            dict(subject=subject, candidate=k, MAE=v, selected=k == bundle["choice"])
            for k, v in bundle["risks"].items()
        )
        if frame is not None:
            frame.loc[frame.seed != SEEDS[0], "S7"] = float("nan")
            predictions.append(frame)
        else:
            print(domain, subject, "no complete cycles", flush=True)
        print(domain, subject, bundle["choice"], round(perf_counter() - start, 2), "s", flush=True)
    if not predictions:
        return
    f = pd.concat(predictions, ignore_index=True)
    if f.duplicated(["subject", "seed", "cycle_id", "endpoint_id"]).any():
        raise ValueError("Duplicate prediction roles")
    columns = ["FGASF", "Original_Meta", "S7"]
    parts = pd.concat(
        [
            evaluate(f[f.seed == SEEDS[0]] if k == "S7" else f, k, domain, a["costs"])
            for k in columns
        ],
        ignore_index=True,
    )
    metrics = summary(parts)
    f["configuration"] = a["action_names"][f.action.to_numpy(int)]
    stamp.unlink(missing_ok=True)
    f.to_csv(out / "Predictions.csv", index=False)
    pd.DataFrame(selections).to_csv(out / "Selection.csv", index=False)
    parts.to_csv(out / "Participants.csv", index=False)
    metrics.to_csv(out / "Scores.csv", index=False)
    stamp.write_text(Model.signature(domain, "Training"), encoding="ascii")
    print(metrics[metrics.seed == SEEDS[0]].to_string(index=False), flush=True)
