"""Model recipes. Each takes a table of inputs and returns probabilities."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from embercast.baseline import fit_climatology


def logistic():
    """Splines let each input bend; the model is still a sum of simple curves."""
    return make_pipeline(
        SimpleImputer(strategy="median"),  # 90-day sums are missing in early 2021
        StandardScaler(),
        SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"),
        StandardScaler(),
        LogisticRegression(C=0.01, max_iter=300),
    )


def forest(seed=0):
    return RandomForestClassifier(
        n_estimators=200, min_samples_leaf=50, max_features=0.33, max_samples=0.4,
        n_jobs=-1, random_state=seed,
    )


def boosting(seed=0, **changes):
    settings = dict(
        learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=300,
        l2_regularization=5.0, max_features=0.5, early_stopping=False, random_state=seed,
    )
    return HistGradientBoostingClassifier(**(settings | changes))


def climatology(world, y, fit_years, predict_years) -> np.ndarray:
    """The reference forecast, as a (day, cell) array."""
    cells = np.flatnonzero(world.usable.ravel())

    def frame(years):
        mask = np.isin(world.days.year, years)
        days = world.days[mask]
        return days, pd.DataFrame(
            {
                "cell": np.tile(cells, len(days)),
                "day": np.repeat(days, len(cells)),
                "fire": y[mask][:, world.usable].ravel(),
            }
        )

    model = fit_climatology(frame(fit_years)[1]).unstack("cell")[cells]
    days, _ = frame(predict_years)
    return model.loc[days.month].to_numpy()
