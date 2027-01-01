"""Live demo: type a syllogism and the TF-IDF baseline labels it."""
from baseline import build
from data import labels, load_splits, texts


def main():
    train, _, _ = load_splits()
    model = build(C=1, ngrams=(1, 1)).fit(texts(train), labels(train))
    tfidf, lr = model[0], model[1]
    names = tfidf.get_feature_names_out()
    print("Type a syllogism, or press Enter to stop.")
    while text := input("\n> ").strip():
        p = model.predict_proba([text])[0, 1]
        print(f"{'valid' if p >= 0.5 else 'invalid'} (probability of valid: {p:.2f})")
        row = tfidf.transform([text])
        effect = sorted(((row[0, j] * lr.coef_[0][j], names[j]) for j in row.indices), key=lambda e: e[0])
        print("words pushing to invalid:", ", ".join(w for v, w in effect[:3] if v < 0))
        print("words pushing to valid:  ", ", ".join(w for v, w in effect[::-1][:3] if v > 0))


if __name__ == "__main__":
    main()
