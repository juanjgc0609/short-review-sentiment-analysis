"""Checks of the cross-validated search used to tune the networks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import models  # noqa: E402
import tuning  # noqa: E402

PROCESSED = ROOT / "data" / "processed"


def test_negation_aware_cleaning_keeps_negations_and_splits_on_punctuation():
    sentence = "Overall I wasn't impressed...the food was NOT good!"
    cleaned = tuning.clean(sentence, "negation_aware").split()
    assert "not" in cleaned and cleaned.count("not") == 2
    assert "impressed" in cleaned and "the" not in cleaned
    assert "impressedthe" not in cleaned


def test_unknown_preprocessing_is_rejected():
    with pytest.raises(ValueError):
        tuning.clean("text", "lemmatised")


def test_tokenizer_only_learns_the_training_vocabulary():
    train, (other,), vocab = tuning.encode(["good food", "bad service"], [["terrible food"]], max_len=4)
    assert vocab == 6
    assert train.shape == (2, 4)
    assert other[0][0] == 1
    assert other[0][1] == 3


def test_dense_model_builds_every_requested_layer():
    model = models.DenseNN(vocab_size=50, embedding_dim=8, max_length=10, dense_units=[16, 8, 4]).build()
    dense_sizes = [layer.units for layer in model.layers if layer.__class__.__name__ == "Dense"]
    assert dense_sizes == [16, 8, 4, 1]


@pytest.mark.parametrize("family", ["dense", "lstm"])
def test_cross_validation_scores_held_out_folds(family):
    frame = pd.read_csv(PROCESSED / "train.csv").sample(160, random_state=0)
    config = {
        "preprocessing": "negation_aware", "max_len": 20, "embedding_dim": 8, "embedding_dropout": 0.0,
        "dense_units": (8,), "units": 8, "bidirectional": True, "dropout_rate": 0.2, "l2_reg": 0.0,
        "learning_rate": 1e-2, "batch_size": 32,
    }
    scores = tuning.cross_validate(family, config, frame.sentence, frame.label, folds=2)
    assert 0.0 <= scores["f1_mean"] <= 1.0
    assert scores["accuracy_std"] >= 0.0


def test_tfidf_baseline_picks_c_by_cross_validation():
    train = pd.read_csv(PROCESSED / "train.csv").sample(400, random_state=1)
    test = pd.read_csv(PROCESSED / "test.csv").sample(100, random_state=1)
    result = tuning.tfidf_logistic_regression(train.sentence, train.label, test.sentence, test.label, "negation_aware", folds=3)
    assert result["C"] in result["cv_f1_by_C"]
    assert result["cv_f1"] == max(result["cv_f1_by_C"].values())
    assert set(result["test"]) == {"accuracy", "precision", "recall", "f1", "cohen_kappa"}
