# Turing Sentiment

Sentiment analysis of short reviews with neural networks: a dummy baseline, a dense network, a vanilla RNN, a bidirectional LSTM and a fine-tuned DistilBERT, compared on the UCI Sentiment Labelled Sentences dataset and related to the memory and state of a Turing machine.

Project of Computación y Estructuras Discretas III (computability and complexity), Universidad Icesi, 2025-2.

**Team:** Juan José Gordillo ([@juanjgc0609](https://github.com/juanjgc0609)) and Anderson Olave ([@OI22A](https://github.com/OI22A)).

## Results

Test set of 600 sentences (300 positive, 300 negative). The values come from `outputs/metrics`.

| Model | Accuracy | Precision | Recall | F1 | Cohen's kappa | Training time |
|---|---|---|---|---|---|---|
| Dense NN | 0.8033 | 0.7708 | 0.8633 | 0.8145 | 0.6067 | 9.0 s |
| Bidirectional LSTM | 0.7950 | 0.7846 | 0.8133 | 0.7987 | 0.5900 | 73.0 s |
| Vanilla RNN | 0.7167 | 0.7124 | 0.7267 | 0.7195 | 0.4333 | 7.4 s |
| Baseline, always positive | 0.5000 | 0.5000 | 1.0000 | 0.6667 | 0.0000 | |
| Baseline, stratified | 0.5200 | 0.5208 | 0.5000 | 0.5102 | 0.0400 | |

DistilBERT, fine-tuned in `notebooks/04_transformer_extension.ipynb`, reached a best validation accuracy of 0.9319 (epoch 3 of 5, validation set of 720 sentences). The test-set evaluation of that notebook was not saved, so its test metrics are not reported here.

Main findings, explained in `docs/report.md`:

- The dense network beats the LSTM on these sentences, which average 6.2 words after preprocessing: word presence matters more than word order.
- The vanilla RNN overfits (99% training accuracy, 70% validation accuracy).
- The pre-trained transformer is clearly ahead of the models trained from scratch.

## Run

Requires Python 3.12 or 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest test              # 5 checks, about 20 seconds on a CPU
```

The checks clean text, load the shipped tokenizer and train each network for one epoch on a small sample, so they confirm that preprocessing, models, training and evaluation work together. They do not repeat the full experiments.

To repeat the experiments, open the notebooks in order with `jupyter notebook`: `01_eda`, `02_baseline_model`, `03_dense_rnn_lstm` and `04_transformer_extension` (DistilBERT needs `torch` and `transformers`, listed at the end of `requirements.txt`). The notebooks read `data/processed` and write metrics and figures to `outputs`; trained models go to `outputs/saved_models`, which is not in the repository.

## Structure

| Path | Contents |
|---|---|
| `src/preprocessing.py` | Text cleaning, tokenizer and data loading |
| `src/models.py` | Dense, RNN and LSTM architectures |
| `src/train.py` | Grid search and training with early stopping |
| `src/evaluate.py` | Metrics, confusion matrices and error analysis |
| `src/visualize.py` | Training curves and comparison charts |
| `notebooks` | Analysis, baseline, neural models and transformer |
| `data/processed` | Train and test splits, tokenizer and its configuration |
| `outputs` | Saved metrics and figures |
| `docs/report.md` | Technical report |
| `logs` | Training logs and experiment notes |
| `prompts` | Record of the generative AI use required by the course |
| `test/smoke_test.py` | Integration checks |

The raw files of the dataset are not included; `data/README.md` explains where to download them.

## Models

| Model | Architecture | Regularisation |
|---|---|---|
| Dense NN | Embedding, global average pooling, dense 128-64-32 | Dropout 0.3, L2 0.0005 |
| Vanilla RNN | Embedding, SimpleRNN 64 | Dropout 0.3, L2 0.0005 |
| LSTM | Embedding, bidirectional LSTM 128 | Dropout 0.5, recurrent dropout 0.2, L2 0.001 |
| DistilBERT | distilbert-base-uncased, 4 frozen layers | Learning rate 2e-5, early stopping |

Hyperparameters of the first three were chosen with 3-fold grid search on the training set.

## Connection to Turing machines

- The dense network has no sequential memory: it averages the embeddings, like a machine that only counts symbols.
- The RNN carries a hidden state from token to token, as a machine carries its state, but vanishing gradients shorten what it can remember.
- The LSTM gates decide what to write, keep and read, which plays the role of controlled writes on a tape.
- Attention reads any position directly, while a Turing machine moves along the tape one cell at a time.

## Contributions

- Juan José Gordillo: preprocessing pipeline, exploratory analysis, baseline, hyperparameter search and dense network.
- Anderson Olave: RNN and LSTM, training infrastructure, transformer, evaluation, visualisation, error analysis and report.

## References

- Kotzias, D., Denil, M., de Freitas, N., and Smyth, P. (2015). From Group to Individual Labels using Deep Features. KDD.
- Hochreiter, S., and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735-1780.
- Vaswani, A., et al. (2017). Attention is All You Need. NeurIPS.
- Sanh, V., et al. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108.
