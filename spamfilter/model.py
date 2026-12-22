"""Portable inference. This module intentionally has no ML dependencies."""

import json
import math
import re
import zlib
from base64 import b64decode
from collections import Counter
from itertools import islice
from pathlib import Path
from struct import unpack

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
BUCKETS = 32768
MAX_WORDS = 4000
TOKEN = re.compile(r"[A-Za-z]{2,}")


def words(text):
    """Keep ASCII words, with the same rule in Python and the browser."""
    return [match[0].lower() for match in islice(TOKEN.finditer(text), MAX_WORDS)]


def features(tokens, bigrams):
    def bucket(term):
        return zlib.crc32(term.encode("ascii")) % BUCKETS

    counts = Counter(bucket(w) for w in tokens)
    if bigrams:
        counts.update(bucket(a + " " + b) for a, b in zip(tokens, tokens[1:]))
    return counts


class Model:
    def __init__(self, params):
        if params["format"] != 1 or params["buckets"] != BUCKETS or params["max_words"] != MAX_WORDS:
            raise ValueError("Incompatible model format")
        self.idf = unpack(f"<{BUCKETS}f", b64decode(params["idf"], validate=True))
        self.weights = unpack(f"<{BUCKETS}f", b64decode(params["weights"], validate=True))
        self.bias = params["bias"]
        self.bigrams = params["bigrams"]
        self.threshold = params["threshold"]

    @classmethod
    def load(cls, path=WEB / "model.json"):
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def score(self, text):
        counts = features(words(text), self.bigrams)
        if not counts:
            raise ValueError("Enter text with at least one English word of two or more letters.")
        dot = norm = 0.0
        for index, count in counts.items():
            value = (1 + math.log(count)) * self.idf[index]
            dot += value * self.weights[index]
            norm += value ** 2
        return 1 / (1 + math.exp(-(self.bias + dot / math.sqrt(norm))))

    def predict(self, text, threshold=None):
        cutoff = self.threshold if threshold is None else threshold
        if type(cutoff) not in (int, float) or not 0 < cutoff < 1:
            raise ValueError("threshold must be a number between 0 and 1, exclusive.")
        score = self.score(text)
        return {"label": "spam" if score >= cutoff else "ham", "score": score, "threshold": cutoff}
