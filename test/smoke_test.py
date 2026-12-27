"""Checks that the modules work together on the processed data shipped with the project."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import evaluate  # noqa: E402
import models  # noqa: E402
import preprocessing  # noqa: E402
import train  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
MODELS = {
    "dense": {"dense_units": [16, 8]},
    "rnn": {"rnn_units": 8},
    "lstm": {"lstm_units": 8, "bidirectional": True},
}


def load(name, rows):
    frame = pd.read_csv(PROCESSED / f"{name}.csv").head(rows)
    return frame["preprocessed"].fillna(""), frame["label"].to_numpy()


def test_clean_text_removes_urls_mentions_and_punctuation():
    text = "Visit https://example.com, @user! GREAT #deal"
    assert preprocessing.clean_text(text) == "visit great"
    assert preprocessing.clean_text(None) == ""


def test_shipped_tokenizer_matches_its_config():
    config = json.loads((PROCESSED / "config.json").read_text())
    tokenizer, loaded = preprocessing.load_tokenizer_config(str(PROCESSED))
    assert loaded == config
    texts, _ = load("train", 20)
    sequences = preprocessing.texts_to_sequences(texts, tokenizer, config["max_len"], config["max_words"])
    assert sequences.shape == (20, config["max_len"])
    assert sequences.max() < config["max_words"]


@pytest.mark.parametrize("kind", MODELS)
def test_model_trains_and_evaluates(kind, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # train_and_evaluate writes to ../outputs
    tokenizer, config = preprocessing.load_tokenizer_config(str(PROCESSED))
    x_text, y = load("train", 96)
    x = preprocessing.texts_to_sequences(x_text, tokenizer, 20, config["max_words"])
    model = models.get_model(kind, config["vocab_size"], embedding_dim=8, max_length=20, **MODELS[kind])
    result = train.train_and_evaluate(model, kind, x[:64], y[:64], x[64:], y[64:], epochs=1, verbose=0)
    metrics, predicted, _ = evaluate.evaluate_model(model.model, x[64:], y[64:], verbose=0)
    assert set(np.unique(predicted)) <= {0, 1}
    assert 0 <= metrics["accuracy"] <= 1
    assert set(result["test_metrics"]) == {"loss", "accuracy", "precision", "recall", "auc"}
    assert result["test_metrics"]["accuracy"] == pytest.approx(metrics["accuracy"])
