"""Metrics computation: F2, F1, precision, recall, FPR with bootstrap CIs."""
from __future__ import annotations

import numpy as np
from typing import Callable, Optional


def f2_score(precision: float, recall: float) -> float:
    """F-beta score with beta=2 (recall-weighted)."""
    denom = 4 * precision + recall
    if denom == 0:
        return 0.0
    return 5 * precision * recall / denom


def compute_all_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict:
    """Compute all detection metrics from ground-truth and predicted labels.

    Both lists must be the same length and contain only 0 or 1.
    Returns a dict with tp, fp, tn, fn, precision, recall, f1, f2, fpr, accuracy.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        return _empty_metrics()

    tn = fp = fn = tp = 0
    for true, pred in zip(y_true, y_pred):
        if true == 1 and pred == 1:
            tp += 1
        elif true == 0 and pred == 1:
            fp += 1
        elif true == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    f2        = f2_score(precision, recall)
    fpr       = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy  = (tp + tn) / (tp + tn + fp + fn)

    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "f2":        round(f2,        4),
        "fpr":       round(fpr,       4),
        "accuracy":  round(accuracy,  4),
        "n_samples": len(y_true),
        "n_vuln":    int(sum(y_true)),
    }


def _empty_metrics() -> dict:
    return {
        "tp": 0, "fp": 0, "tn": 0, "fn": 0,
        "precision": 0.0, "recall": 0.0,
        "f1": 0.0, "f2": 0.0, "fpr": 0.0, "accuracy": 0.0,
        "n_samples": 0, "n_vuln": 0,
    }


def bootstrap_ci(
    y_true: list[int],
    y_pred: list[int],
    metric_fn: Callable[[list[int], list[int]], float],
    n: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute a bootstrap confidence interval for a given metric function.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        metric_fn: A function (y_true, y_pred) -> float.
        n: Number of bootstrap resamples.
        alpha: Significance level (0.05 → 95% CI).
        seed: Random seed.

    Returns:
        (lower_bound, upper_bound)
    """
    rng = np.random.default_rng(seed)
    arr_true = np.array(y_true)
    arr_pred = np.array(y_pred)
    scores: list[float] = []

    for _ in range(n):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        try:
            score = metric_fn(arr_true[idx].tolist(), arr_pred[idx].tolist())
            scores.append(score)
        except Exception:
            pass

    if not scores:
        return 0.0, 0.0
    return (
        float(np.percentile(scores, 100 * alpha / 2)),
        float(np.percentile(scores, 100 * (1 - alpha / 2))),
    )


def compute_metrics_with_ci(
    y_true: list[int],
    y_pred: list[int],
    bootstrap_n: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute metrics plus 95% bootstrap confidence intervals for F2 and F1."""
    base = compute_all_metrics(y_true, y_pred)

    def _f2(yt, yp):
        m = compute_all_metrics(yt, yp)
        return m["f2"]

    def _f1(yt, yp):
        m = compute_all_metrics(yt, yp)
        return m["f1"]

    if len(y_true) >= 10:
        f2_lo, f2_hi = bootstrap_ci(y_true, y_pred, _f2, n=bootstrap_n, seed=seed)
        f1_lo, f1_hi = bootstrap_ci(y_true, y_pred, _f1, n=bootstrap_n, seed=seed)
    else:
        f2_lo = f2_hi = base["f2"]
        f1_lo = f1_hi = base["f1"]

    base["f2_ci"] = (round(f2_lo, 4), round(f2_hi, 4))
    base["f1_ci"] = (round(f1_lo, 4), round(f1_hi, 4))
    return base


def majority_vote(labels: list[Optional[int]]) -> Optional[int]:
    """Aggregate labels from multiple repetitions by majority vote.

    Returns None if more than half of the votes are None (parse failures).
    """
    valid = [l for l in labels if l is not None]
    if len(valid) < (len(labels) / 2):
        return None  # Too many failures
    ones = sum(1 for l in valid if l == 1)
    zeros = len(valid) - ones
    return 1 if ones > zeros else 0


from typing import Optional  # noqa: E402
