"""Fit the baselines per outer fold and return out-of-fold predictions."""

import warnings

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def alpha_of(c):
    """Return the penalty that scikit-learn 1.10 uses in place of C."""
    return 1 / c


def fit_logistic(x, y, groups, params):
    """Fit scaler + L2 logistic regression, with C chosen inside the given data."""
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=params["max_iter"], tol=params["tol"])
    )
    inner = StratifiedGroupKFold(
        params["inner_folds"], shuffle=True, random_state=params["inner_seed"]
    )
    # Ascending C, because GridSearchCV keeps the first of several equal scores.
    search = GridSearchCV(
        model,
        {"logisticregression__alpha": [alpha_of(c) for c in sorted(params["c_grid"])]},
        scoring="roc_auc",
        cv=inner,
        error_score="raise",
    )
    with warnings.catch_warnings(), threadpool_limits(1):
        warnings.simplefilter("error", ConvergenceWarning)
        return search.fit(x, y, groups=groups)


def out_of_fold(images, folds, x, params, shuffle_rng=None):
    """Predict each clean image with the model of the fold that tests it.

    x=None gives the prevalence baseline. With shuffle_rng, the training labels
    are permuted within each fold; the test labels are never touched.
    Returns (prediction table, {fold: fitted search}).
    """
    row_of = pd.Series(images.index, index=images["image_id"])
    y, groups = images["y"].to_numpy(), images["group_id"].to_numpy()
    score = np.full(len(images), np.nan)
    chosen_c = np.full(len(images), np.nan)
    models = {}
    c_of = {alpha_of(c): c for c in params["c_grid"]}
    for k, (train_ids, test_ids) in folds.items():
        train, test = row_of[train_ids].to_numpy(), row_of[test_ids].to_numpy()
        y_train = y[train] if shuffle_rng is None else shuffle_rng.permutation(y[train])
        if x is None:
            score[test] = logit(y_train.mean())
            continue
        models[k] = fit_logistic(x[train], y_train, groups[train], params)
        score[test] = models[k].decision_function(x[test])
        chosen_c[test] = c_of[models[k].best_params_["logisticregression__alpha"]]
    if np.isnan(score).any():
        raise ValueError("Some clean images were not predicted")
    table = images[["image_id", "group_id", "fold", "has_annotation", "y"]].copy()
    table["logit"], table["probability"], table["c"] = score, expit(score), chosen_c
    return table, models
