"""Scores. Predictions and outcomes are (day, cell) arrays."""

import numpy as np

EPS = 1e-6


def brier(y, p):
    return (p - y) ** 2


def logloss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def skill(y, p, reference, loss=brier) -> float:
    return float(1 - loss(y, p).sum() / loss(y, reference).sum())


def capture(y, p, share=0.10) -> float:
    """Share of fires inside the riskiest `share` of all cell-days."""
    order = np.argsort(-p.ravel(), kind="stable")[: int(p.size * share)]
    return float(y.ravel()[order].sum() / y.sum())


def block_weights(n_days: int, reps: int, block: int, seed: int) -> np.ndarray:
    """(reps, day) counts from resampling whole blocks of days with replacement."""
    rng = np.random.default_rng(seed)
    blocks = np.arange(n_days) // block
    picks = rng.multinomial(blocks.max() + 1, np.full(blocks.max() + 1, 1 / (blocks.max() + 1)), size=reps)
    return picks[:, blocks]


def interval(values) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def skill_interval(y, p, reference, loss=brier, reps=4000, block=7, seed=0):
    w = block_weights(len(y), reps, block, seed)
    a, b = loss(y, p).sum(axis=1), loss(y, reference).sum(axis=1)
    return interval(1 - (w @ a) / (w @ b))


def gain_interval(y, new, old, reference, loss=brier, reps=4000, block=7, seed=0):
    """Skill(new) - skill(old), with its interval. Paired: same days for both."""
    w = block_weights(len(y), reps, block, seed)
    a, b, c = (loss(y, q).sum(axis=1) for q in (new, old, reference))
    return float((b.sum() - a.sum()) / c.sum()), interval((w @ b - w @ a) / (w @ c))


def reliability(y, p, bins=10):
    """Equal-count bins: [(mean prediction, observed rate, rows)]."""
    order = np.argsort(p.ravel(), kind="stable")
    return [
        (float(p.ravel()[i].mean()), float(y.ravel()[i].mean()), len(i))
        for i in np.array_split(order, bins)
    ]


def precision_recall_at(y, p, share=0.10) -> tuple[float, float]:
    """Flag the riskiest `share` of cell-days: (share of flags that burned, share of fires flagged)."""
    order = np.argsort(-p.ravel(), kind="stable")[: int(p.size * share)]
    hits = y.ravel()[order].sum()
    return float(hits / len(order)), float(hits / y.sum())


def ranking(y, p) -> dict:
    """Threshold-free ranking scores. A useless model gets ROC 0.5 and PR-AUC equal to the base rate."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y, p = y.ravel(), p.ravel()
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "base_rate": float(y.mean()),
    }
