"""Secondary metrics: check them against cases with known answers."""

import numpy as np

from embercast.evaluate import precision_recall_at, ranking


def test_precision_recall_at_top_share():
    # 10 cell-days, 3 fires. The top 1 (10%) is a fire: precision 1, recall 1/3.
    y = np.array([[1, 0, 0, 0, 1], [0, 0, 1, 0, 0]], float)
    p = np.array([[0.9, 0.1, 0.2, 0.3, 0.05], [0.0, 0.4, 0.15, 0.01, 0.02]])
    assert precision_recall_at(y, p, share=0.1) == (1.0, 1 / 3)
    # Top 3: 0.9 (fire), 0.4 (no), 0.3 (no).
    precision, recall = precision_recall_at(y, p, share=0.3)
    assert np.isclose(precision, 1 / 3) and np.isclose(recall, 1 / 3)


def test_ranking_scores_for_useless_and_perfect_models():
    rng = np.random.default_rng(0)
    y = (rng.random((400, 50)) < 0.02).astype(float)
    useless = ranking(y, rng.random(y.shape))
    assert abs(useless["roc_auc"] - 0.5) < 0.03
    assert abs(useless["pr_auc"] - useless["base_rate"]) < 0.01
    perfect = ranking(y, y + 0.01 * rng.random(y.shape))
    assert perfect["roc_auc"] == 1.0 and perfect["pr_auc"] == 1.0
