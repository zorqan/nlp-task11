"""TF-IDF + Logistic Regression: tuning on validation, one test run, ablations."""
import json
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from data import ROOT, labels, load_splits, texts
from scoring import score

LOGIC_WORDS = ["all", "every", "any", "each", "some", "no", "not", "none", "nothing",
               "few", "number", "only", "never", "cannot", "without", "are", "is"]


def build(C=1.0, ngrams=(1, 2), stop_words=None, vocabulary=None):
    tfidf = TfidfVectorizer(lowercase=True, ngram_range=ngrams, stop_words=stop_words,
                            vocabulary=vocabulary, token_pattern=r"(?u)\b\w+\b")
    return make_pipeline(tfidf, LogisticRegression(C=C, max_iter=2000, random_state=42))


def main():
    train, val, test = load_splits()
    tuning = []
    for ngrams in [(1, 1), (1, 2)]:
        for C in [0.1, 1, 10]:
            m = build(C, ngrams).fit(texts(train), labels(train))
            s = score(val, m.predict(texts(val)))
            tuning.append({"C": C, "ngrams": ngrams, **{k: s[k] for k in ["ACC", "TCE", "CS"]}})
            print(tuning[-1])
    best = max(tuning, key=lambda r: (r["CS"], r["ACC"]))
    C, ngrams = best["C"], best["ngrams"]

    start = time.time()
    model = build(C, ngrams).fit(texts(train), labels(train))
    seconds = time.time() - start
    preds = [int(p) for p in model.predict(texts(test))]
    tfidf, lr = model[0], model[1]
    order = lr.coef_[0].argsort()
    names = tfidf.get_feature_names_out()
    weights = {"valid": [[names[i], float(lr.coef_[0][i])] for i in order[::-1][:12]],
               "invalid": [[names[i], float(lr.coef_[0][i])] for i in order[:12]]}

    # Ablations: one change each, same C. Used for analysis, never for model choice.
    def run(name, conclusion=False, **kw):
        m = build(**{"C": C, "ngrams": ngrams, **kw}).fit(texts(train, conclusion), labels(train))
        s = score(test, m.predict(texts(test, conclusion)))
        return {"name": name, "features": len(m[0].get_feature_names_out()), **s}

    other = (1, 1) if ngrams == (1, 2) else (1, 2)
    ablations = [
        run("Full model"),
        run("Single words only" if other == (1, 1) else "Words and word pairs", ngrams=other),
        run("Stop words removed", stop_words="english"),
        run("Logic words only", vocabulary=LOGIC_WORDS, ngrams=(1, 1)),
        run("Conclusion only", conclusion=True),
    ]
    out = {"best": best, "tuning": tuning, "n_features": len(names), "train_seconds": seconds,
           "test": score(test, preds), "predictions": preds, "weights": weights,
           "ablations": ablations}
    (ROOT / "results" / "baseline.json").write_text(json.dumps(out, indent=1))
    print("BEST", best, "features", len(names), "seconds", round(seconds, 3))
    print("TEST", {k: v for k, v in out["test"].items()})
    for a in ablations:
        print(a["name"], a["features"], round(a["ACC"], 2), round(a["TCE"], 2), round(a["CS"], 2))
    print(json.dumps(weights))


if __name__ == "__main__":
    main()
