"""Check that bert.py runs end to end with a tiny random BERT. Scores mean nothing."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from data import load_splits, texts

with tempfile.TemporaryDirectory() as d:
    words = sorted({w for t in texts(load_splits()[0]) for w in re.findall(r"\w+|[^\w\s]", t.lower())})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    Path(d, "vocab.txt").write_text("\n".join(vocab))
    BertTokenizer(str(Path(d, "vocab.txt"))).save_pretrained(d)
    BertForSequenceClassification(BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, num_labels=2)).save_pretrained(d)
    subprocess.run([sys.executable, "bert.py", "--model", d, "--out", "smoke.json"],
                   cwd=ROOT / "src", check=True)
(ROOT / "results" / "smoke.json").rename("/tmp/smoke.json")
print("smoke test passed")
