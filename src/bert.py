"""Fine-tune bert-base-uncased: tune the learning rate, then run three seeds."""
import argparse
import json
import platform
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from data import ROOT, labels, load_splits, texts
from scoring import score

MODEL = "bert-base-uncased"
LEARNING_RATES = [2e-5, 3e-5, 5e-5]
SEEDS = [42, 43, 44]
EPOCHS, BATCH, MAX_LEN, DECAY, WARMUP = 5, 16, 64, 0.01, 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def loader(tok, rows, conclusion, shuffle=False, seed=0):
    enc = tok(texts(rows, conclusion), padding="max_length", truncation=True,
              max_length=MAX_LEN, return_tensors="pt")
    data = [{**{k: v[i] for k, v in enc.items()}, "labels": torch.tensor(y)}
            for i, y in enumerate(labels(rows))]
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(data, batch_size=BATCH, shuffle=shuffle, generator=gen)


@torch.no_grad()
def predict(model, batches):
    model.eval()
    preds, loss, n = [], 0.0, 0
    for b in batches:
        b = {k: v.to(DEVICE) for k, v in b.items()}
        out = model(**b)
        preds += out.logits.argmax(-1).tolist()
        loss += out.loss.item() * len(b["labels"])
        n += len(b["labels"])
    return preds, loss / n


def train_one(name, lr, seed, splits, conclusion=False, test=False):
    """Train one model, keep the epoch with the best validation CS."""
    train, val, test_rows = splits
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    # label 1 = valid, 0 = invalid. Dropout 0.1 and cross-entropy are the defaults.
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(DEVICE)
    tr = loader(tok, train, conclusion, shuffle=True, seed=seed)
    va = loader(tok, val, conclusion)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=DECAY)
    steps = EPOCHS * len(tr)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    history, best, best_state = [], (-1.0, -1.0), None
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for b in tr:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item() * len(b["labels"])
        preds, val_loss = predict(model, va)
        s = score(val, preds)
        history.append({"epoch": epoch, "train_loss": total / len(train),
                        "val_loss": val_loss, **{k: s[k] for k in ["ACC", "TCE", "CS"]}})
        print(f"lr={lr} seed={seed}", history[-1], flush=True)
        if (s["CS"], s["ACC"]) > best:
            best = (s["CS"], s["ACC"])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
    run = {"lr": lr, "seed": seed, "best_epoch": best_epoch, "val_CS": best[0],
           "val_ACC": best[1], "history": history, "train_seconds": time.time() - start}
    if test:
        model.load_state_dict(best_state)
        preds, _ = predict(model, loader(tok, test_rows, conclusion))
        run["test"] = score(test_rows, preds)
        run["predictions"] = preds
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default="bert.json")
    args = ap.parse_args()
    splits = load_splits()

    # Learning rate is chosen on validation only, with seed 42.
    tuning = [train_one(args.model, lr, SEEDS[0], splits) for lr in LEARNING_RATES]
    lr = max(tuning, key=lambda r: (r["val_CS"], r["val_ACC"]))["lr"]
    print("chosen learning rate:", lr)

    runs = [train_one(args.model, lr, s, splits, test=True) for s in SEEDS]
    ablation = [train_one(args.model, lr, s, splits, conclusion=True, test=True) for s in SEEDS]

    def summary(rs):
        return {k: {"mean": float(np.mean([r["test"][k] for r in rs])),
                    "std": float(np.std([r["test"][k] for r in rs], ddof=1)),
                    "min": min(r["test"][k] for r in rs), "max": max(r["test"][k] for r in rs)}
                for k in ["ACC", "TCE", "CS", "macro_F1"]}

    tok = AutoTokenizer.from_pretrained(args.model)
    longest = max(len(tok(t)["input_ids"]) for rows in splits for t in texts(rows))

    import sklearn
    import transformers
    out = {"model": args.model, "longest_tokens": longest, "lr": lr, "tuning": tuning, "runs": runs,
           "summary": summary(runs), "ablation_conclusion_only": ablation,
           "ablation_summary": summary(ablation),
           "environment": {"python": platform.python_version(), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                           "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"}}
    (ROOT / "results" / args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
