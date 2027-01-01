"""All metrics. ACC, TCE and CS come from the organisers' own script."""
import importlib.util

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from data import GROUPS, REPO, labels


def _official():
    path = REPO / "evaluation_kit" / "task 1 & 3" / "evaluation_script.py"
    spec = importlib.util.spec_from_file_location("official", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(rows, preds):
    """rows: list of records. preds: list of 0/1, where 1 means valid."""
    off = _official()
    pred_rows = [{"id": r["id"], "validity": bool(p)} for r, p in zip(rows, preds)]
    gt = {r["id"]: r for r in rows}
    acc, _, _ = off.calculate_accuracy(rows, pred_rows, "validity", "validity")
    sub = [off.calculate_subgroup_accuracy(gt, pred_rows, v, p)[0] for v, p in GROUPS]
    keys = ["acc_plausible_valid", "acc_implausible_valid",
            "acc_plausible_invalid", "acc_implausible_invalid"]
    tce = off.calculate_content_effect_bias(dict(zip(keys, sub)))["tot_content_effect"]
    cs = off.calculate_smooth_combined_metric(acc, tce)
    y = labels(rows)
    p, r, f, _ = precision_recall_fscore_support(y, preds, labels=[1, 0], zero_division=0)
    return {
        "ACC": acc, "TCE": tce, "CS": cs, "macro_F1": 100 * f.mean(),
        "valid": {"P": 100 * p[0], "R": 100 * r[0], "F1": 100 * f[0]},
        "invalid": {"P": 100 * p[1], "R": 100 * r[1], "F1": 100 * f[1]},
        "groups": sub,
        # rows: true valid, true invalid. columns: predicted valid, predicted invalid
        "confusion": confusion_matrix(y, preds, labels=[1, 0]).tolist(),
    }
