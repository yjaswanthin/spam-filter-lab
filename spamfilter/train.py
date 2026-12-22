"""Select on validation F1, freeze the model, then evaluate its portable export."""

import argparse
import json
from array import array
from base64 import b64encode
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .data import DEFAULT_DATA, DIGEST, SOURCE, acquire, prepare, read_csv
from .model import BUCKETS, MAX_WORDS, WEB, Model, features

SEED = 42


def split(labels):
    indices = np.arange(len(labels))
    rest, test = train_test_split(indices, test_size=0.20, random_state=SEED, stratify=labels)
    train, validation = train_test_split(
        rest, test_size=0.25, random_state=SEED, stratify=labels[rest]
    )
    return train, validation, test


def counts(documents, indices, bigrams):
    columns, values, offsets = array("i"), array("i"), array("i", [0])
    for i in indices:
        row = features(documents[i].split(), bigrams)
        columns.extend(row.keys())
        values.extend(row.values())
        offsets.append(len(columns))
    return csr_matrix((values, columns, offsets), shape=(len(indices), BUCKETS), dtype=float)


def metrics(tp, fp, fn, tn):
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def sweep(labels, scores):
    spam = labels == 1
    positives = int(spam.sum())
    for step in range(1, 100):
        flagged = scores >= step / 100
        tp = int((flagged & spam).sum())
        fp = int(flagged.sum()) - tp
        yield {"threshold": step / 100, **metrics(tp, fp, positives - tp, len(labels) - positives - fp)}


def encode(vector):
    """Float32, little-endian. No fitted Python objects or email vocabulary."""
    return b64encode(vector.astype("<f4").tobytes()).decode("ascii")


def select_model(documents, labels, train, validation):
    best, params, trials = None, None, []
    for bigrams in (False, True):
        tfidf = TfidfTransformer(sublinear_tf=True)
        x_train = tfidf.fit_transform(counts(documents, train, bigrams))
        x_val = tfidf.transform(counts(documents, validation, bigrams))
        for c in (1.0, 10.0, 50.0):
            classifier = LogisticRegression(C=c, solver="liblinear", tol=1e-6, max_iter=500, random_state=SEED)
            classifier.fit(x_train, labels[train])
            scores = classifier.predict_proba(x_val)[:, 1]
            result = max(sweep(labels[validation], scores), key=lambda r: (r["f1"], r["precision"]))
            trial = {"bigrams": bigrams, "C": c, **result}
            print("Validation", trial, flush=True)
            trials.append(trial)
            rank = result["f1"], result["precision"]
            if best is None or rank > best:
                best = rank
                params = {
                    "format": 1, "buckets": BUCKETS, "max_words": MAX_WORDS,
                    "bigrams": bigrams, "C": c, "threshold": result["threshold"],
                    "bias": float(classifier.intercept_[0]),
                    "idf": encode(tfidf.idf_), "weights": encode(classifier.coef_[0]),
                }
    return params, trials


def evaluate(model, documents, labels, indices):
    """Use the same weights, text normalization and arithmetic as CLI prediction."""
    scores = np.array([model.score(documents[i]) for i in indices])
    truth = labels[indices]
    curve = list(sweep(truth, scores))
    summary = next(row for row in curve if row["threshold"] == model.threshold)
    summary = {
        **summary,
        "roc_auc": float(roc_auc_score(truth, scores)),
        "average_precision": float(average_precision_score(truth, scores)),
    }
    return summary, [[r[k] for k in ("threshold", "tp", "fp", "fn", "tn")] for r in curve]


def run(path, output):
    documents, labels, audit = prepare(read_csv(acquire(path)))
    print("Corpus", audit, flush=True)
    labels = np.array(labels)
    train, validation, test = split(labels)
    # Keep native reductions consistent across hosts with different core counts.
    with threadpool_limits(limits=1):
        params, trials = select_model(documents, labels, train, validation)
    model = Model(params)
    val_summary, _ = evaluate(model, documents, labels, validation)
    summary, curve = evaluate(model, documents, labels, test)

    def size(indices):
        return {"total": len(indices), "spam": int(labels[indices].sum()), "ham": int((labels[indices] == 0).sum())}

    report = {
        "source": SOURCE, "sha256": DIGEST, "audit": audit, "seed": SEED,
        "splits": {"train": size(train), "validation": size(validation), "test": size(test)},
        "model": {k: params[k] for k in ("buckets", "max_words", "bigrams", "C", "threshold")},
        "trials": trials, "validation": val_summary, "test": summary,
        "curve_columns": ["threshold", "tp", "fp", "fn", "tn"], "curve": curve,
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("model", params), ("metrics", report)):
        (output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"splits": report["splits"], "model": report["model"], "test": summary}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Verified CSV snapshot, downloaded if missing")
    parser.add_argument("--out", type=Path, default=WEB, help="Output directory for model and evaluation")
    args = parser.parse_args()
    run(args.data, args.out)
