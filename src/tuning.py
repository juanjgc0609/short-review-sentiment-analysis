"""Hyperparameter search with stratified cross-validation on the training split only.

Every candidate is scored by k-fold cross-validation: the tokenizer is fitted
on the training part of each fold, early stopping uses a slice of that same
training part, and the score is measured on the held-out fold. The test split
is touched only once, by ``evaluate_on_test``, after a configuration has been
chosen.
"""

import random
import re
import string
import time

import numpy as np
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from preprocessing import STOPWORDS

layers = tf.keras.layers
l2 = tf.keras.regularizers.l2

NEGATIONS = {
    "no", "nor", "not", "never", "nothing", "nobody", "none", "neither", "nowhere",
    "don", "don't", "didn", "didn't", "doesn", "doesn't", "isn", "isn't", "wasn", "wasn't",
    "aren", "aren't", "weren", "weren't", "won", "won't", "wouldn", "wouldn't", "couldn",
    "couldn't", "shouldn", "shouldn't", "hasn", "hasn't", "haven", "haven't", "hadn", "hadn't",
    "mustn", "mustn't", "needn", "needn't", "mightn", "mightn't", "ain", "very", "too", "only",
    "but", "against",
}
_PUNCTUATION = re.compile(f"[{re.escape(string.punctuation)}]")


def clean(text, variant):
    """Normalise a sentence.

    ``stopwords_removed`` reproduces the original pipeline (punctuation deleted,
    every NLTK stopword removed, negations included). ``negation_aware`` expands
    "n't" to " not", turns punctuation into spaces so that words never merge, and
    keeps negations, intensifiers and contrast words.
    """
    text = text.lower() if isinstance(text, str) else ""
    text = re.sub(r"http\S+|www\S+|\S+@\S+|@\w+|#\w+", " ", text)
    if variant == "stopwords_removed":
        words = text.translate(str.maketrans("", "", string.punctuation)).split()
        return " ".join(w for w in words if w not in STOPWORDS)
    if variant == "negation_aware":
        text = re.sub(r"n't\b", " not", text)
        words = _PUNCTUATION.sub(" ", text).split()
        return " ".join(w for w in words if w not in STOPWORDS or w in NEGATIONS)
    raise ValueError(f"unknown preprocessing variant {variant!r}")


def encode(train_texts, other_texts, max_len, padding="post"):
    """Fit a tokenizer on ``train_texts`` and turn both lists into padded index arrays."""
    tokenizer = tf.keras.preprocessing.text.Tokenizer(oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)

    def to_array(texts):
        sequences = tokenizer.texts_to_sequences(texts)
        return tf.keras.preprocessing.sequence.pad_sequences(sequences, maxlen=max_len, padding=padding, truncating="post")

    return to_array(train_texts), [to_array(t) for t in other_texts], len(tokenizer.word_index) + 1


def build_model(family, vocab_size, max_len, config):
    """Embedding followed by the family-specific encoder.

    The dense model averages only real tokens (padding is masked). Recurrent
    models read left-padded sequences, so their final state follows the last
    real word.
    """
    inputs = layers.Input(shape=(max_len,))
    x = layers.Embedding(vocab_size, config["embedding_dim"], mask_zero=family == "dense")(inputs)
    x = layers.SpatialDropout1D(config["embedding_dropout"])(x)
    if family == "dense":
        x = layers.GlobalAveragePooling1D()(x)
        for units in config["dense_units"]:
            x = layers.Dense(units, activation="relu", kernel_regularizer=l2(config["l2_reg"]))(x)
            x = layers.Dropout(config["dropout_rate"])(x)
    elif family == "lstm":
        recurrent = layers.LSTM(config["units"], kernel_regularizer=l2(config["l2_reg"]))
        x = layers.Bidirectional(recurrent)(x) if config["bidirectional"] else recurrent(x)
        x = layers.Dropout(config["dropout_rate"])(x)
    elif family == "rnn":
        x = layers.SimpleRNN(config["units"], kernel_regularizer=l2(config["l2_reg"]))(x)
        x = layers.Dropout(config["dropout_rate"])(x)
    else:
        raise ValueError(f"unknown model family {family!r}")
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"]),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def fit_predict(family, config, train_texts, y_train, eval_texts, seed, max_epochs=40):
    """Train on ``train_texts`` (10 % held out for early stopping) and return probabilities for ``eval_texts``."""
    seed_everything(seed)
    fit_texts, stop_texts, y_fit, y_stop = train_test_split(
        train_texts, y_train, test_size=0.1, stratify=y_train, random_state=seed
    )
    padding = "post" if family == "dense" else "pre"
    X_fit, (X_stop, X_eval), vocab_size = encode(fit_texts, [stop_texts, eval_texts], config["max_len"], padding)
    model = build_model(family, vocab_size, config["max_len"], config)
    early = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    history = model.fit(
        X_fit, y_fit, validation_data=(X_stop, y_stop), epochs=max_epochs,
        batch_size=config["batch_size"], callbacks=[early], verbose=0,
    )
    probabilities = model.predict(X_eval, verbose=0).ravel()
    tf.keras.backend.clear_session()
    return probabilities, len(history.history["loss"])


def metrics(y_true, probabilities):
    predicted = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted),
        "f1": f1_score(y_true, predicted),
        "cohen_kappa": cohen_kappa_score(y_true, predicted),
    }


def cross_validate(family, config, sentences, labels, folds=5, seed=0):
    """Mean and standard deviation of the held-out F1 and accuracy over stratified folds."""
    texts = np.array([clean(s, config["preprocessing"]) for s in sentences], dtype=object)
    labels = np.asarray(labels)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    f1s, accuracies = [], []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(texts, labels)):
        probabilities, _ = fit_predict(
            family, config, list(texts[train_idx]), labels[train_idx], list(texts[valid_idx]), seed + fold
        )
        scores = metrics(labels[valid_idx], probabilities)
        f1s.append(scores["f1"])
        accuracies.append(scores["accuracy"])
    return {
        "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
        "accuracy_mean": float(np.mean(accuracies)), "accuracy_std": float(np.std(accuracies)),
    }


def sample_config(space, rng):
    return {name: values[rng.integers(len(values))] for name, values in space.items()}


def random_search(family, space, sentences, labels, n_iter, folds=5, seed=0, log=print):
    """Evaluate ``n_iter`` distinct random configurations and return them sorted by mean CV F1."""
    rng = np.random.default_rng(seed)
    seen, results = set(), []
    while len(results) < n_iter:
        config = sample_config(space, rng)
        key = repr(sorted(config.items()))
        if key in seen:
            continue
        seen.add(key)
        start = time.time()
        scores = cross_validate(family, config, sentences, labels, folds=folds, seed=seed)
        results.append({"config": config, **scores, "seconds": round(time.time() - start, 1)})
        log(f"[{family} {len(results)}/{n_iter}] F1 {scores['f1_mean']:.4f} +/- {scores['f1_std']:.4f}  {config}")
    return sorted(results, key=lambda r: r["f1_mean"], reverse=True)


def evaluate_on_test(family, config, train_sentences, y_train, test_sentences, y_test, seeds=(0, 1, 2, 3, 4)):
    """Retrain the chosen configuration with several seeds and score each run on the test split."""
    train_texts = [clean(s, config["preprocessing"]) for s in train_sentences]
    test_texts = [clean(s, config["preprocessing"]) for s in test_sentences]
    runs = []
    for seed in seeds:
        start = time.time()
        probabilities, epochs = fit_predict(family, config, train_texts, np.asarray(y_train), test_texts, seed)
        runs.append({"seed": seed, "epochs": epochs, "seconds": round(time.time() - start, 1), **metrics(np.asarray(y_test), probabilities)})
    return runs


def tfidf_logistic_regression(train_sentences, y_train, test_sentences, y_test, preprocessing, folds=5, seed=0):
    """Word and bigram TF-IDF with logistic regression; C chosen by stratified CV on the training split."""
    train_texts = [clean(s, preprocessing) for s in train_sentences]
    test_texts = [clean(s, preprocessing) for s in test_sentences]
    y_train = np.asarray(y_train)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    cv = {}
    for C in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        scores = []
        for train_idx, valid_idx in splitter.split(train_texts, y_train):
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
            X = vectorizer.fit_transform([train_texts[i] for i in train_idx])
            model = LogisticRegression(alpha=1.0 / C, max_iter=5000).fit(X, y_train[train_idx])
            predicted = model.predict(vectorizer.transform([train_texts[i] for i in valid_idx]))
            scores.append(f1_score(y_train[valid_idx], predicted))
        cv[C] = float(np.mean(scores))
    best_C = max(cv, key=cv.get)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    model = LogisticRegression(alpha=1.0 / best_C, max_iter=5000).fit(vectorizer.fit_transform(train_texts), y_train)
    probabilities = model.predict_proba(vectorizer.transform(test_texts))[:, 1]
    return {"C": best_C, "cv_f1": cv[best_C], "cv_f1_by_C": cv, "test": metrics(np.asarray(y_test), probabilities)}
