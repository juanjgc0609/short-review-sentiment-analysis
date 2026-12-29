"""Random search with 5-fold cross-validation for the dense, RNN and LSTM models.

Usage, from the repository root:

    python scripts/tune_models.py            # full search, about 40 minutes on a 4-core CPU
    python scripts/tune_models.py --quick    # two configurations per family, for a smoke run

Results go to outputs/metrics/tuning: every configuration with its CV scores,
the chosen configuration of each family, and its test metrics over five seeds.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tuning import evaluate_on_test, random_search, tfidf_logistic_regression  # noqa: E402

COMMON = {
    "preprocessing": ["stopwords_removed", "negation_aware"],
    "embedding_dropout": [0.0, 0.2, 0.4],
    "dropout_rate": [0.2, 0.3, 0.5],
    "l2_reg": [0.0, 1e-5, 1e-4, 1e-3],
    "learning_rate": [1e-3, 3e-3, 1e-2],
    "batch_size": [16, 32, 64],
}
SPACES = {
    "dense": {
        **COMMON,
        "max_len": [20, 40],
        "embedding_dim": [16, 32, 64, 128],
        "dense_units": [(16,), (32,), (64,), (64, 32), (128, 64)],
    },
    "rnn": {
        **COMMON,
        "max_len": [20, 30],
        "embedding_dim": [16, 32, 64],
        "units": [16, 32, 64],
        "learning_rate": [1e-3, 3e-3],
    },
    "lstm": {
        **COMMON,
        "max_len": [20, 30],
        "embedding_dim": [32, 64, 128],
        "units": [16, 32, 64],
        "bidirectional": [False, True],
        "learning_rate": [1e-3, 3e-3],
    },
}
BUDGET = {"dense": 60, "rnn": 20, "lstm": 30}


def to_jsonable(value):
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def summarise(runs):
    keys = ["accuracy", "precision", "recall", "f1", "cohen_kappa"]
    return {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))} for k in keys}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    train = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    out = ROOT / "outputs" / "metrics" / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "search_log.txt", "w", encoding="utf-8")

    def echo(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    summary = {}
    for preprocessing in ("stopwords_removed", "negation_aware"):
        result = tfidf_logistic_regression(train.sentence, train.label, test.sentence, test.label, preprocessing, folds=args.folds)
        summary[f"tfidf_logreg_{preprocessing}"] = to_jsonable(result)
        echo(f"[tfidf {preprocessing}] C={result['C']} CV F1 {result['cv_f1']:.4f} test {result['test']}")

    for family, space in SPACES.items():
        n_iter = 2 if args.quick else BUDGET[family]
        folds = 2 if args.quick else args.folds
        results = random_search(family, space, train.sentence, train.label, n_iter=n_iter, folds=folds, log=echo)
        (out / f"{family}_search.json").write_text(json.dumps(to_jsonable(results), indent=2))
        best = results[0]
        seeds = (0, 1) if args.quick else (0, 1, 2, 3, 4)
        runs = evaluate_on_test(family, best["config"], train.sentence, train.label, test.sentence, test.label, seeds=seeds)
        summary[family] = to_jsonable({"config": best["config"], "cv": {k: v for k, v in best.items() if k != "config"},
                                       "test_runs": runs, "test": summarise(runs)})
        echo(f"[{family}] best {best['config']} -> test F1 {summary[family]['test']['f1']['mean']:.4f}")

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.close()


if __name__ == "__main__":
    main()
