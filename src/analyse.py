"""Compare the two models: McNemar's test, error lists and all report figures."""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from statsmodels.stats.contingency_tables import mcnemar

from data import GROUP_NAMES, GROUPS, ROOT, labels, load_splits, texts
from forms import NAMES, conclusion_form
from scoring import score

PURPLE, TEAL, INK, GREY = "#6B3FA0", "#17A398", "#1F2937", "#E5E7EB"
LOGIC = ["some", "every", "not", "no", "all"]
FIG = ROOT / "figures"
INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ["Times New Roman", "Liberation Serif", "DejaVu Serif"] if f in INSTALLED)
plt.rcParams.update({"font.family": FONT,
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


def bars(ax, x, values, width, colour, label, fmt="{:.0f}", err=None):
    b = ax.bar(x, values, width, color=colour, label=label, yerr=err,
               error_kw={"lw": 1, "capsize": 3, "ecolor": INK})
    for i, r in enumerate(b):
        top = r.get_height() + (err[1][i] if err is not None else 0)
        ax.text(r.get_x() + r.get_width() / 2, top + 1.5, fmt.format(values[i]),
                ha="center", va="bottom", fontsize=9, color=INK)


def main():
    train, val, test = load_splits()
    base = json.loads((ROOT / "results" / "baseline.json").read_text())
    bert = json.loads((ROOT / "results" / "bert.json").read_text())
    y = np.array(labels(test))
    bp = np.array(base["predictions"])

    # McNemar's exact test, one per seed
    tests = []
    for run in bert["runs"]:
        a, b = bp == y, np.array(run["predictions"]) == y
        table = [[int((a & b).sum()), int((a & ~b).sum())],
                 [int((~a & b).sum()), int((~a & ~b).sum())]]
        tests.append({"seed": run["seed"], "both_right": table[0][0], "only_baseline": table[0][1],
                      "only_bert": table[1][0], "both_wrong": table[1][1],
                      "p": float(mcnemar(table, exact=True).pvalue)})
        print(tests[-1])

    # TCE is the mean of two parts: gaps between plausible and implausible items,
    # and gaps between valid and invalid items
    def parts(g):
        return {"plausibility_gap": (abs(g[0] - g[1]) + abs(g[2] - g[3])) / 2,
                "validity_gap": (abs(g[0] - g[2]) + abs(g[1] - g[3])) / 2}
    tce = {"baseline": parts(base["test"]["groups"]),
           "bert": [parts(r["test"]["groups"]) for r in bert["runs"]]}
    print("TCE parts", tce)

    # Errors: how many seeds miss each test example
    wrong = np.array([np.array(r["predictions"]) != y for r in bert["runs"]])
    errors = [{"text": t["syllogism"], "validity": t["validity"], "plausibility": t["plausibility"],
               "bert_seeds_wrong": int(wrong[:, i].sum()), "baseline_wrong": bool(bp[i] != y[i])}
              for i, t in enumerate(test)]
    by_group = {n: [int(sum(wrong[:, i].sum() == k for i, t in enumerate(test)
                            if (t["validity"], t["plausibility"]) == g)) for k in range(4)]
                for n, g in zip(GROUP_NAMES, GROUPS)}
    print("BERT errors by group (missed by 0,1,2,3 seeds):", by_group)

    # A rule that never reads the premises: majority training label per conclusion form
    form = {n: [conclusion_form(t) for t in texts(rows, conclusion_only=True)]
            for n, rows in [("train", train), ("test", test)]}
    y_train = np.array(labels(train))
    bert_acc = 1 - wrong.mean(0)
    forms, rule = {}, {}
    for f in NAMES:
        tr = np.array(form["train"]) == f
        te = np.array(form["test"]) == f
        rule[f] = int(y_train[tr].mean() >= 0.5)
        row = {"train_n": int(tr.sum()), "train_valid_pct": 100 * y_train[tr].mean()}
        for name, v in [("valid", 1), ("invalid", 0)]:
            m = te & (y == v)
            row[name] = {"n": int(m.sum()), "baseline": 100 * float((bp == y)[m].mean()),
                         "bert": 100 * float(bert_acc[m].mean())}
        forms[f] = row
        print(f, rule[f], row)
    rule_score = score(test, [rule[f] for f in form["test"]])
    print("form rule", {k: round(rule_score[k], 2) for k in ["ACC", "TCE", "CS"]})
    agree = [float(np.mean([p == rule[f] for p, f in zip(r["predictions"], form["test"])]))
             for r in bert["runs"]]
    print("BERT agrees with the rule:", agree)
    (ROOT / "results" / "analysis.json").write_text(json.dumps(
        {"mcnemar": tests, "errors_by_group": by_group, "forms": forms, "form_rule": rule_score, "tce_parts": tce,
         "rule_agreement": agree, "errors": errors}, indent=1))

    # Figure: text length and logic words
    fig, (l, r) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    full = train + val
    l.hist([len(t.split()) for t in texts(full)], bins=range(14, 42, 2), color=PURPLE, edgecolor="white")
    l.set(xlabel="Words per syllogism", ylabel="Examples")
    share = [[100 * np.mean([bool(re.search(rf"\b{w}\b", x["syllogism"].lower()))
                             for x in full if x["validity"] == v]) for w in LOGIC] for v in (True, False)]
    x = np.arange(len(LOGIC))
    bars(r, x - .2, share[0], .36, PURPLE, "Valid")
    bars(r, x + .2, share[1], .36, TEAL, "Invalid")
    r.set_xticks(x, LOGIC)
    r.set(ylabel="% of examples", ylim=(0, 85))
    r.legend(frameon=False, ncol=2, loc="upper center", fontsize=9)
    save(fig, "eda.png")

    # Figure: group accuracy
    g = np.array([r["test"]["groups"] for r in bert["runs"]])
    mean = g.mean(0)
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    x = np.arange(4)
    bars(ax, x - .2, base["test"]["groups"], .36, PURPLE, "TF-IDF + Logistic Regression", "{:.1f}")
    bars(ax, x + .2, mean, .36, TEAL, "BERT (mean, range over 3 seeds)", "{:.1f}",
         err=[mean - g.min(0), g.max(0) - mean])
    ax.axhline(50, color="#6B7280", lw=1, ls="--")
    ax.set_xticks(x, [n.replace(", ", ",\n") for n in GROUP_NAMES])
    ax.set(ylabel="Accuracy (%)", ylim=(0, 125), yticks=range(0, 101, 20))
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=9)
    save(fig, "groups.png")

    # Figure: accuracy by conclusion form
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    for ax, side in zip(axes, ["valid", "invalid"]):
        bars(ax, x - .2, [forms[f][side]["baseline"] for f in NAMES], .36, PURPLE, "TF-IDF + LR")
        bars(ax, x + .2, [forms[f][side]["bert"] for f in NAMES], .36, TEAL, "BERT")
        ax.set_xticks(x, [NAMES[f].replace(" are ", "\nare ") + f"\n(n={forms[f][side]['n']})"
                          for f in NAMES], fontsize=8)
        ax.set(title=f"{side.capitalize()} arguments", ylim=(0, 125), yticks=range(0, 101, 20))
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(frameon=False, ncol=2, loc="upper center", fontsize=8)
    save(fig, "forms.png")

    # Figure: confusion matrices (BERT run with the median test CS)
    runs = sorted(bert["runs"], key=lambda r: r["test"]["CS"])
    mid = runs[1]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6))
    for ax, (title, m) in zip(axes, [("TF-IDF + LR", base["test"]["confusion"]),
                                     (f"BERT, seed {mid['seed']}", mid["test"]["confusion"])]):
        ax.imshow(m, cmap="Purples", vmin=0, vmax=110)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, m[i][j], ha="center", va="center", fontsize=13,
                        color="white" if m[i][j] > 60 else INK)
        ax.set_xticks([0, 1], ["Valid", "Invalid"])
        ax.set_yticks([0, 1], ["Valid", "Invalid"])
        ax.set(title=title, xlabel="Predicted", ylabel="True")
    save(fig, "confusion.png")

    # Figure: learning curves
    fig, (l, r) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for run, style in zip(bert["runs"], ["-", "--", ":"]):
        e = [h["epoch"] for h in run["history"]]
        l.plot(e, [h["train_loss"] for h in run["history"]], style, color=PURPLE, label=f"Train, seed {run['seed']}")
        l.plot(e, [h["val_loss"] for h in run["history"]], style, color=TEAL, label=f"Val., seed {run['seed']}")
        r.plot(e, [h["CS"] for h in run["history"]], style, color=TEAL, marker="o", ms=4, label=f"Seed {run['seed']}")
    for ax, t in [(l, "Loss"), (r, "Validation combined score")]:
        ax.set(xlabel="Epoch", ylabel=t, xticks=range(1, 6))
        ax.grid(axis="y", color=GREY)
        ax.legend(frameon=False, fontsize=7)
    save(fig, "curves.png")


if __name__ == "__main__":
    main()
