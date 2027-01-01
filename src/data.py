"""Load the official Subtask 1 data, remove train/test overlap, make the split."""
import json
import subprocess
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "semeval_2026_task_11"
URL = "https://github.com/neuro-symbolic-ai/semeval_2026_task_11"
SPLIT_SEED = 42
GROUPS = [(True, True), (True, False), (False, True), (False, False)]
GROUP_NAMES = ["Valid, plausible", "Valid, implausible",
               "Invalid, plausible", "Invalid, implausible"]


def download():
    """The data has no stated licence, so we clone it and never re-publish it."""
    if not REPO.exists():
        REPO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", URL, str(REPO)], check=True)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_splits():
    """Return train (766), validation (192) and test (191) lists of records."""
    download()
    full = _read(REPO / "train_data" / "subtask 1" / "train_data.json")
    test = _read(REPO / "test_data" / "subtask 1" / "test_data_subtask_1.json")
    test_texts = {x["syllogism"] for x in test}
    clean = [x for x in full if x["syllogism"] not in test_texts]
    groups = [f"{x['validity']}-{x['plausibility']}" for x in clean]
    train, val = train_test_split(
        clean, test_size=0.2, random_state=SPLIT_SEED, stratify=groups)
    return train, val, test


def texts(rows, conclusion_only=False):
    out = [x["syllogism"] for x in rows]
    return [split_sentences(t)[-1] for t in out] if conclusion_only else out


def split_sentences(text):
    parts = [p.strip() for p in text.replace("?", ".").replace("!", ".").split(".")]
    return [p + "." for p in parts if p]


def labels(rows):
    return [int(x["validity"]) for x in rows]


def count_groups(rows):
    return [sum((x["validity"], x["plausibility"]) == g for x in rows) for g in GROUPS]


if __name__ == "__main__":
    for name, rows in zip(["train", "val", "test"], load_splits()):
        print(name, len(rows), count_groups(rows))
