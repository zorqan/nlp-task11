# Content versus Formal Reasoning (SemEval-2026 Task 11, Subtask 1)

Group 11, NLP (03007401), Al-Ahliyya Amman University.

We compare TF-IDF with Logistic Regression against a fine-tuned bert-base-uncased
on judging whether English syllogisms are logically valid.

| Model | ACC | TCE | CS |
|---|---|---|---|
| TF-IDF + Logistic Regression | 63.87 | 11.95 | 17.94 |
| BERT, mean of 3 seeds | 73.47 | 4.96 | 27.62 |

Higher is better for ACC and CS, lower is better for TCE.

## Files

- `src/data.py` downloads the official data, removes the overlap and makes the splits
- `src/scoring.py` calls the organisers' evaluation script
- `src/baseline.py` tunes, tests and ablates the baseline
- `src/bert.py` tunes BERT, trains three seeds and runs the conclusion-only ablation
- `src/forms.py` sorts conclusions into the four classical forms
- `src/demo.py` labels a syllogism that you type, for the live demo
- `src/analyse.py` runs McNemar's test, the error analysis and the figures
- `tests/smoke_test.py` checks `bert.py` with a tiny random model
- `results/` holds every score and prediction, `figures/` the report figures

## Run on your own machine

Python 3.13. A GPU is needed only for `bert.py`.

    git clone https://github.com/zorqan/nlp-task11
    cd nlp-task11
    pip install -r requirements.txt
    cd src
    python data.py
    python baseline.py
    python bert.py
    python analyse.py

## The notebook

`Group11_Task11.ipynb` has the whole project in one file, with explanations, results and charts.
It runs in Google Colab or Jupyter in about a minute and loads our saved BERT results.
To train BERT again, choose the T4 GPU under Runtime > Change runtime type and set
`RETRAIN_BERT = True` in the first code cell. Training takes about ten minutes.

The split seed is 42. The BERT seeds are 42, 43 and 44. GPU arithmetic is not fully
deterministic, so BERT scores can move slightly between runs.

## Data

The organisers' repository states no licence, so the data is not copied here.
`data.py` clones it from https://github.com/neuro-symbolic-ai/semeval_2026_task_11
