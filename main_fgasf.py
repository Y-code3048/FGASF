"""Train and evaluate FGASF on the native participant splits."""

import argparse
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["Yasar", "SWIFTIES", "Thomas", "all"], default="all")
    parser.add_argument("--output_dir", type=Path, default=Path("Results"))
    parser.add_argument(
        "--jobs", type=int, default=1, help="Parallel CPU workers for shared training folds"
    )
    parser.add_argument("--fold", help="Held-out participant ID for a single dataset")
    args = parser.parse_args()
    if args.jobs < 1 or (args.fold and args.dataset == "all"):
        parser.error("Use positive --jobs and select a dataset when using --fold")
    os.environ["FGASF_OUTPUT"] = str(args.output_dir.resolve())
    from Core.Train import train

    domains = ["Thomas", "SWIFTIES", "Yasar"] if args.dataset == "all" else [args.dataset]
    for domain in domains:
        train(domain, args.fold, args.jobs)


if __name__ == "__main__":
    main()
