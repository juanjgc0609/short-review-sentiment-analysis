# Turing Sentiment

Sentiment analysis of short reviews with neural networks: a dummy baseline, a dense network, a vanilla RNN, a bidirectional LSTM and a fine-tuned DistilBERT, compared on the UCI Sentiment Labelled Sentences dataset and related to the memory and state of a Turing machine.

## Results

Test set of 600 sentences (300 positive, 300 negative), never used to choose a model. Each configuration was selected by 5-fold stratified cross-validation on the training split (`scripts/tune_models.py`, see [Hyperparameter search](#hyperparameter-search)); neural networks are reported as the mean and standard deviation of five training runs with different seeds.

| Model | Accuracy | Precision | Recall | F1 | Cohen's kappa |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.837 | 0.826 | 0.853 | **0.839** | 0.673 |
| LSTM | 0.818 ± 0.010 | 0.789 ± 0.025 | 0.870 ± 0.031 | 0.827 ± 0.006 | 0.635 ± 0.020 |
| Dense NN | 0.818 ± 0.012 | 0.800 ± 0.024 | 0.851 ± 0.015 | 0.824 ± 0.007 | 0.637 ± 0.024 |
| Vanilla RNN | 0.741 ± 0.018 | 0.725 ± 0.025 | 0.781 ± 0.050 | 0.750 ± 0.020 | 0.481 ± 0.036 |
| Baseline, always positive | 0.500 | 0.500 | 1.000 | 0.667 | 0.000 |
| Baseline, stratified | 0.520 | 0.521 | 0.500 | 0.510 | 0.040 |

Compared with the first version of the networks (single runs chosen by 3-fold grid search over a small grid), the search raised test F1 from 0.815 to 0.824 for the dense network, from 0.799 to 0.827 for the LSTM and from 0.720 to 0.750 for the RNN. The first-version figures are kept in `outputs/metrics` and produced by the notebooks.

DistilBERT, fine-tuned in `notebooks/04_transformer_extension.ipynb`, reached a best validation accuracy of 0.9319 (epoch 3 of 5, validation set of 720 sentences). The test-set evaluation of that notebook was not saved, so its test metrics are not reported here.

Main findings, explained in `docs/report.md`:

- On sentences that average 6.2 words after preprocessing, word presence carries most of the signal: a linear model on TF-IDF unigrams and bigrams matches or beats every network trained from scratch, and the tuned LSTM is only marginally ahead of the dense network.
- Keeping negations matters. The original preprocessing removes "not", "no" and similar words with the NLTK stopwords (14% of the sentences contain one) and glues words across punctuation; the negation-aware variant keeps them and splits on punctuation, and it was selected for every model.
- The vanilla RNN overfits (99% training accuracy, 70% validation accuracy in the first version); heavier dropout and L2 reduce but do not close the gap.
- The pre-trained transformer is clearly ahead of the models trained from scratch.

## Run

Requires Python 3.12 or 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest test              # 12 checks, about 30 seconds on a CPU
```

The checks clean text, load the shipped tokenizer, train each network for one epoch on a small sample and exercise the cross-validation and the TF-IDF baseline, so they confirm that preprocessing, models, training and evaluation work together. They do not repeat the full experiments.

To repeat the hyperparameter search (about one hour on a laptop CPU; `--quick` runs a reduced version in a few minutes):

```bash
python scripts/tune_models.py
```

It writes the log of every candidate, the full search per model and a `summary.json` with the chosen configurations and their test metrics to `outputs/metrics/tuning`.

To repeat the experiments, open the notebooks in order with `jupyter notebook`: `01_eda`, `02_baseline_model`, `03_dense_rnn_lstm` and `04_transformer_extension` (DistilBERT needs `torch` and `transformers`, listed at the end of `requirements.txt`). The notebooks read `data/processed` and write metrics and figures to `outputs`; trained models go to `outputs/saved_models`, which is not in the repository.

## Structure

| Path | Contents |
|---|---|
| `src/preprocessing.py` | Text cleaning, tokenizer and data loading |
| `src/models.py` | Dense, RNN and LSTM architectures |
| `src/train.py` | Grid search and training with early stopping |
| `src/tuning.py` | Negation-aware cleaning, cross-validated random search, TF-IDF baseline |
| `scripts/tune_models.py` | Hyperparameter search and final evaluation |
| `src/evaluate.py` | Metrics, confusion matrices and error analysis |
| `src/visualize.py` | Training curves and comparison charts |
| `notebooks` | Analysis, baseline, neural models and transformer |
| `data/processed` | Train and test splits, tokenizer and its configuration |
| `outputs` | Saved metrics and figures; `outputs/metrics/tuning` holds the search |
| `docs/report.md` | Technical report |
| `logs` | Training logs and experiment notes |
| `test` | Integration checks and tests of the tuning code |

The raw files of the dataset are not included; `data/README.md` explains where to download them.

## Models

| Model | Chosen architecture | Regularisation | Training |
|---|---|---|---|
| TF-IDF + logistic regression | Unigrams and bigrams, sublinear term frequency | C = 16 by cross-validation | |
| Dense NN | Embedding 32, global average pooling, dense 16 | Embedding dropout 0.4, dropout 0.3, L2 0.001 | Adam 0.001, batch 32 |
| Vanilla RNN | Embedding 16, SimpleRNN 64 | Embedding dropout 0.4, dropout 0.5, L2 0.001 | Adam 0.003, batch 16 |
| LSTM | Embedding 128, LSTM 16 | Embedding dropout 0.4, dropout 0.3, L2 0.00001 | Adam 0.001, batch 32 |
| DistilBERT | distilbert-base-uncased, 4 frozen layers | Learning rate 2e-5, early stopping | |

All networks read sequences of 20 tokens and stop early on a validation slice of each training fold.

## Hyperparameter search

Random search with stratified 5-fold cross-validation on the 2 400 training sentences: 60 candidates for the dense network, 20 for the RNN and 30 for the LSTM, drawn from the preprocessing variant, embedding size, layer sizes, embedding and layer dropout, L2 penalty, learning rate, batch size and sequence length (and, for the LSTM, a bidirectional layer). The tokenizer is fitted inside each fold, so no fold sees vocabulary from its validation part. The best candidate by mean F1 is retrained on the whole training split with five seeds and evaluated once on the test split. For TF-IDF, C is chosen the same way from 0.25 to 16.

## Connection to Turing machines

- The dense network has no sequential memory: it averages the embeddings, like a machine that only counts symbols.
- The RNN carries a hidden state from token to token, as a machine carries its state, but vanishing gradients shorten what it can remember.
- The LSTM gates decide what to write, keep and read, which plays the role of controlled writes on a tape.
- Attention reads any position directly, while a Turing machine moves along the tape one cell at a time.

## Authors

- Juan José Gordillo ([@juanjgc0609](https://github.com/juanjgc0609)): preprocessing pipeline, exploratory analysis, baseline, hyperparameter search and dense network.
- Anderson Olave ([@OI22A](https://github.com/OI22A)): RNN and LSTM, training infrastructure, transformer, evaluation, visualisation, error analysis and report.

## References

- Kotzias, D., Denil, M., de Freitas, N., and Smyth, P. (2015). From Group to Individual Labels using Deep Features. KDD.
- Hochreiter, S., and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735-1780.
- Vaswani, A., et al. (2017). Attention is All You Need. NeurIPS.
- Sanh, V., et al. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108.
