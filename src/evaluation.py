"""Metrics, group bootstrap and calibration, reused in every phase.

AUROC and AUPRC are computed per fold and averaged. Brier score, calibration
slope and calibration intercept use the pooled out-of-fold predictions.

Every metric accepts integer weights per image, so a bootstrap sample is a row
of counts. A weight of 2 is the same as listing the image twice.

A prediction table has the columns image_id, group_id, fold, y, logit and
probability, with one row per test image.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

METRICS = ("auroc", "auprc", "brier", "calibration_slope", "calibration_intercept")


def auroc(y, score, weights=None):
    """Return the AUROC per weight row: P(malignant > benign), ties count half."""
    w = _weights(weights, len(y))
    pos, neg = y == 1, y == 0
    diff = score[pos][:, None] - score[neg][None, :]
    wins = (diff > 0) + 0.5 * (diff == 0)
    total = w[:, pos].sum(axis=1) * w[:, neg].sum(axis=1)
    return ((w[:, pos] @ wins) * w[:, neg]).sum(axis=1) / total


def auprc(y, score, weights=None):
    """Return the average precision per weight row, with ties as one threshold."""
    w = _weights(weights, len(y))
    order = np.argsort(-score, kind="stable")
    last = np.append(np.flatnonzero(np.diff(score[order])), len(y) - 1)
    w = w[:, order]
    tp = np.cumsum(w * (y[order] == 1), axis=1)[:, last]
    predicted = np.cumsum(w, axis=1)[:, last]
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    return (np.diff(tp, axis=1, prepend=0) * precision).sum(axis=1) / tp[:, -1]


def brier(y, probability, weights=None):
    """Return the weighted mean squared error of the probabilities."""
    w = _weights(weights, len(y))
    return w @ (probability - y) ** 2 / w.sum(axis=1)


def calibration_slope(y, logit, weights=None, max_iter=100, tol=1e-9):
    """Return the coefficient of the logit in an unpenalised logistic regression."""
    w = _weights(weights, len(y))
    a, b = np.zeros(len(w)), np.zeros(len(w))
    for _ in range(max_iter):
        mu = expit(a[:, None] + b[:, None] * logit)
        residual, h = w * (y - mu), w * mu * (1 - mu)
        ga, gb = residual.sum(axis=1), residual @ logit
        haa, hab, hbb = h.sum(axis=1), h @ logit, h @ logit**2
        det = haa * hbb - hab**2
        step_a, step_b = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a + step_a, b + step_b
        if max(np.abs(step_a).max(), np.abs(step_b).max()) < tol:
            return b
    raise RuntimeError("The calibration slope did not converge")


def calibration_intercept(y, logit, weights=None, max_iter=100, tol=1e-9):
    """Return calibration-in-the-large: the intercept with the slope fixed at 1."""
    w = _weights(weights, len(y))
    c = np.zeros(len(w))
    for _ in range(max_iter):
        mu = expit(c[:, None] + logit)
        step = (w * (y - mu)).sum(axis=1) / (w * mu * (1 - mu)).sum(axis=1)
        c = c + np.clip(step, -1, 1)
        if np.abs(step).max() < tol:
            return c
    raise RuntimeError("The calibration intercept did not converge")


def _weights(weights, n):
    return np.ones((1, n)) if weights is None else np.atleast_2d(weights).astype(float)


def per_fold(table, metric, weights=None):
    """Return an array (weight rows x folds) of AUROC or AUPRC."""
    w = _weights(weights, len(table))
    y, score = table["y"].to_numpy(), table["logit"].to_numpy()
    fold = table["fold"].to_numpy()
    function = {"auroc": auroc, "auprc": auprc}[metric]
    return np.column_stack(
        [function(y[fold == k], score[fold == k], w[:, fold == k]) for k in np.unique(fold)]
    )


def all_metrics(table, weights=None):
    """Return {metric: array with one value per weight row}.

    The calibration slope is undefined (NaN) if the logit is constant in every
    fold, as for the prevalence baseline.
    """
    y, logit = table["y"].to_numpy(), table["logit"].to_numpy()
    n_rows = len(_weights(weights, len(y)))
    result = {m: per_fold(table, m, weights).mean(axis=1) for m in ("auroc", "auprc")}
    result["brier"] = brier(y, table["probability"].to_numpy(), weights)
    constant = (table.groupby("fold")["logit"].nunique() == 1).all()
    result["calibration_slope"] = (
        np.full(n_rows, np.nan) if constant else calibration_slope(y, logit, weights)
    )
    result["calibration_intercept"] = calibration_intercept(y, logit, weights)
    return result


def bootstrap_weights(table, n_bootstrap, seed):
    """Return image counts (samples x images) of a stratified group bootstrap.

    Whole groups are drawn with replacement within each fold and class. The
    result depends only on the images, not on the predictions, so two models
    on the same images get the same samples.
    """
    if (table.groupby("group_id")[["fold", "y"]].nunique() > 1).any(axis=None):
        raise ValueError("A group spans two folds or two classes")
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_bootstrap, len(table)))
    codes = table["group_id"].to_numpy()
    for _, part in table.groupby(["fold", "y"], sort=True):
        names = np.unique(part["group_id"])
        counts = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), n_bootstrap)
        for j, name in enumerate(names):
            weights[:, codes == name] = counts[:, [j]]
    return weights


def _interval(values, confidence):
    tail = (1 - confidence) / 2
    return np.quantile(values, [tail, 1 - tail])


def _summary(estimate, samples, confidence):
    rows = []
    for metric in METRICS:
        low, high = _interval(samples[metric], confidence)
        rows.append(
            {"metric": metric, "estimate": estimate[metric][0], "ci_low": low, "ci_high": high}
        )
    return pd.DataFrame(rows)


def evaluate(table, n_bootstrap, seed, confidence=0.95):
    """Return every metric with its percentile bootstrap interval."""
    table = table.sort_values("image_id", ignore_index=True)
    weights = bootstrap_weights(table, n_bootstrap, seed)
    return _summary(all_metrics(table), all_metrics(table, weights), confidence)


def paired_difference(table_a, table_b, n_bootstrap, seed, confidence=0.95):
    """Return metric(a) - metric(b) on the same images and bootstrap samples."""
    a = table_a.sort_values("image_id", ignore_index=True)
    b = table_b.sort_values("image_id", ignore_index=True)
    keys = ["image_id", "group_id", "fold", "y"]
    if not a[keys].equals(b[keys]):
        raise ValueError("The two models were not evaluated on the same images")
    weights = bootstrap_weights(a, n_bootstrap, seed)
    point_a, point_b = all_metrics(a), all_metrics(b)
    boot_a, boot_b = all_metrics(a, weights), all_metrics(b, weights)
    return _summary(
        {m: point_a[m] - point_b[m] for m in METRICS},
        {m: boot_a[m] - boot_b[m] for m in METRICS},
        confidence,
    )


def fold_table(table):
    """Return image counts, prevalence, AUROC, AUPRC and Brier score per fold."""
    rows = []
    for k, part in table.groupby("fold"):
        y = part["y"].to_numpy()
        rows.append(
            {
                "fold": k,
                "n_images": len(part),
                "prevalence": y.mean(),
                "auroc": auroc(y, part["logit"].to_numpy())[0],
                "auprc": auprc(y, part["logit"].to_numpy())[0],
                "brier": brier(y, part["probability"].to_numpy())[0],
            }
        )
    return pd.DataFrame(rows)


def calibration_curve(table, n_bins):
    """Return mean prediction and malignant share in about equally filled bins.

    Images with the same probability always share a bin, so ties can give fewer
    bins. Splitting them would need an arbitrary order.
    """
    rank = table["probability"].rank(method="min").astype(int) - 1
    grouped = table.groupby(rank * n_bins // len(table))
    curve = pd.DataFrame(
        {
            "n_images": grouped.size(),
            "mean_predicted": grouped["probability"].mean(),
            "observed_malignant": grouped["y"].mean(),
        }
    ).reset_index(drop=True)
    return curve.rename_axis("bin").reset_index()


def plot_calibration(curves, path):
    """Draw one calibration panel per model from {title: curve table}."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, blue, surface = "#191919", "#666666", "#e7e7e7", "#257de0", "#ffffff"
    fig, axes = plt.subplots(
        1, len(curves), figsize=(3.1 * len(curves), 3.6), sharex=True, sharey=True, squeeze=False
    )
    fig.patch.set_facecolor(surface)
    for ax, (title, curve) in zip(axes[0], curves.items()):
        ax.set_facecolor(surface)
        ax.grid(color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.plot([0, 1], [0, 1], color=muted, linewidth=1, linestyle=(0, (4, 3)))
        ax.plot(
            curve["mean_predicted"], curve["observed_malignant"], color=blue, linewidth=2,
            marker="o", markersize=8, markeredgecolor=surface, markeredgewidth=2, clip_on=False,
        )
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.set_title(title, color=ink, fontsize=11, loc="left")
        ax.tick_params(colors=muted, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0][0].set_ylabel("Observed malignant share", color=muted)
    fig.supxlabel("Mean predicted probability of malignancy (dashed: perfect calibration)",
                  color=muted, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
