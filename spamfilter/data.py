"""Download a pinned CSV snapshot and build a deduplicated email corpus."""

import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from .model import ROOT, words

REVISION = "611f16bda8d2c9b23b661976abfab84d6adbc183"
SOURCE = f"https://raw.githubusercontent.com/rtajeswar01/email-spam-dataset-dev/{REVISION}/dataset.csv"
DIGEST = "94884a0d7eef534f5fb9f66e6f45adfcbf9cc003db01d2ffbaa08384a9407cde"
DEFAULT_DATA = ROOT / "data" / "dataset.csv"


def verify(data):
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("The CSV does not match the pinned Enron-Spam snapshot.")


def acquire(path=DEFAULT_DATA):
    if path.is_file():
        verify(path.read_bytes())
    else:
        print("Downloading the Enron-Spam snapshot...", file=sys.stderr)
        with urlopen(SOURCE, timeout=120) as response:
            data = response.read(52_000_000)
        verify(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def read_csv(path):
    csv.field_size_limit(5_000_000)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["ID", "Subject", "Message", "Date", "Spam/Ham"]:
            raise ValueError("Unexpected CSV schema")
        for row in reader:
            if row["Spam/Ham"] not in ("spam", "ham") or None in row:
                raise ValueError(f"Invalid row at line {reader.line_num}")
            yield row["Subject"] + " " + row["Message"], int(row["Spam/Ham"] == "spam")


def prepare(rows):
    """Keep one per normalized input. Drop all copies if labels disagree."""
    counts = Counter(raw=0, empty=0, conflicting=0, duplicates=0)
    unique = {}
    for text, label in rows:
        counts["raw"] += 1
        key = " ".join(words(text))
        if not key:
            counts["empty"] += 1
            continue
        previous, copies = unique.get(key, (label, 0))
        unique[key] = (label if previous == label else None, copies + 1)

    documents, labels = [], []
    for key, (label, copies) in unique.items():
        if label is None:
            counts["conflicting"] += copies
        else:
            counts["duplicates"] += copies - 1
            documents.append(key)
            labels.append(label)
    counts["retained"] = len(labels)
    return documents, labels, dict(counts)
