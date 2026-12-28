"""Audit the public EB-NeRD validation week against a complete in-view prediction file."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("auc", "mrr", "ndcg@5", "ndcg@10")


def align(raw, predictions):
    """Restore logged candidate order for the organizer's tie handling only."""
    if raw.empty or not raw.impression_id.is_unique:
        raise ValueError("expected unique raw impressions")
    sizes = raw.article_ids_inview.str.len().to_numpy()
    if (sizes < 2).any() or sizes.sum() != len(predictions):
        raise ValueError("incomplete candidate population")
    groups = np.repeat(raw.impression_id.to_numpy(), sizes)
    items = np.concatenate(raw.article_ids_inview)
    keys = pd.MultiIndex.from_arrays([groups, items])
    supplied = pd.MultiIndex.from_arrays([
        pd.to_numeric(predictions.group_id), pd.to_numeric(predictions.item_id)])
    if not keys.is_unique or not supplied.is_unique:
        raise ValueError("duplicate candidates")
    order = supplied.get_indexer(keys)
    if (order < 0).any():
        raise ValueError("missing or unexpected candidates")
    clicked = raw.article_ids_clicked
    positives = pd.MultiIndex.from_arrays([
        np.repeat(raw.impression_id.to_numpy(), clicked.str.len().to_numpy()),
        np.concatenate(clicked),
    ]).unique()  # Repeated clicks still give one binary label.
    labels = keys.isin(positives).astype(int)
    scores = predictions.score.to_numpy(dtype=float)[order]
    if (labels.sum() != len(positives)
            or not np.array_equal(labels, predictions.label.to_numpy()[order])
            or not np.array_equal(np.repeat(raw.user_id.to_numpy(), sizes),
                                  pd.to_numeric(predictions.user_id).to_numpy()[order])
            or not np.isfinite(scores).all()):
        raise ValueError("invalid predictions or ground truth mismatch")
    return sizes, labels, scores


def score(sizes, labels, scores):
    """Return one row per impression. AUC gives half credit to tied pairs."""
    starts = sizes.cumsum() - sizes
    result = np.empty((len(sizes), len(METRICS)))
    for size in np.unique(sizes):
        rows = np.flatnonzero(sizes == size)
        offsets = starts[rows, None] + np.arange(size)
        y, p = labels[offsets], scores[offsets]
        n = y.sum(axis=1)
        if (n == 0).any() or (n == size).any():
            raise ValueError("each impression needs positive and negative labels")
        ranks = pd.DataFrame(p).rank(axis=1, method="average").to_numpy()
        result[rows, 0] = ((y * ranks).sum(axis=1) - n * (n + 1) / 2) / (n * (size - n))
        ranked = np.take_along_axis(y, np.argsort(p, axis=1)[:, ::-1], axis=1)
        result[rows, 1] = (ranked / np.arange(1, size + 1)).sum(axis=1) / n
        for col, k in enumerate((5, 10), 2):
            discount = 1 / np.log2(np.arange(2, min(size, k) + 2))
            ideal = discount.cumsum()[np.minimum(n, k) - 1]
            result[rows, col] = (ranked[:, :k] * discount).sum(axis=1) / ideal
    return result


def audit(raw, path):
    predictions = pd.read_parquet(path, columns=["group_id", "item_id", "user_id", "label", "score"],
                                  filters=[("split", "=", "test")])
    arrays = align(raw, predictions)
    return score(*arrays), arrays


def paired_interval(users, differences, repeats=1000):
    """Resample users with replacement and preserve impression weights."""
    ids = pd.factorize(users)[0]
    counts = np.bincount(ids)
    sums = np.stack([np.bincount(ids, weights=d) for d in differences.T], axis=1)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(repeats):
        sample = rng.integers(len(counts), size=len(counts))
        draws.append(sums[sample].sum(axis=0) / counts[sample].sum())
    return dict(zip(METRICS, np.quantile(draws, [0.025, 0.975], axis=0).T.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--behaviors", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    raw = pd.read_parquet(args.behaviors, columns=[
        "impression_id", "user_id", "article_ids_inview", "article_ids_clicked"])
    metrics, (_, labels, _) = audit(raw, args.predictions)
    result = dict(impressions=len(raw), candidates=len(labels), positives=int(labels.sum()),
                  metrics=dict(zip(METRICS, metrics.mean(axis=0).tolist())))
    if args.reference:
        reference, _ = audit(raw, args.reference)
        result["paired_delta_95"] = paired_interval(raw.user_id, metrics - reference)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
