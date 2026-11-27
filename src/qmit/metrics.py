"""Classification metrics with percentile bootstrap 95% confidence intervals over images.

Binary (PneumoniaMNIST, positive = pneumonia): AUC, accuracy, sensitivity, specificity.
Multi-class (BRISC): macro one-vs-rest AUC, accuracy, macro sensitivity and
specificity, and per-class sensitivity / specificity.
Predicted label = argmax of the softmax (0.5 threshold in the binary case).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

N_BOOT = 2000
BOOT_SEED = 12345


def point_metrics(y: np.ndarray, prob: np.ndarray, classes: list[str]) -> dict:
    pred = prob.argmax(1)
    k = prob.shape[1]
    out = {"accuracy": float((pred == y).mean())}
    if k == 2:
        out["auc"] = float(roc_auc_score(y, prob[:, 1]))
        pos, neg = y == 1, y == 0
        out["sensitivity"] = float((pred[pos] == 1).mean())
        out["specificity"] = float((pred[neg] == 0).mean())
        return out
    out["auc_macro"] = float(roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=list(range(k))))
    sens, spec = [], []
    for c in range(k):
        p, n = y == c, y != c
        sens.append(float((pred[p] == c).mean()))
        spec.append(float((pred[n] != c).mean()))
        out[f"sensitivity_{classes[c]}"] = sens[-1]
        out[f"specificity_{classes[c]}"] = spec[-1]
    out["sensitivity_macro"] = float(np.mean(sens))
    out["specificity_macro"] = float(np.mean(spec))
    return out


def bootstrap(y: np.ndarray, prob: np.ndarray, classes: list[str], n_boot: int = N_BOOT,
              seed: int = BOOT_SEED) -> dict:
    point = point_metrics(y, prob, classes)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in point}
    skipped = 0
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < prob.shape[1]:
            skipped += 1
            continue
        m = point_metrics(y[i], prob[i], classes)
        for k, v in m.items():
            draws[k].append(v)
    res = {}
    for k, v in point.items():
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        res[k] = {"value": v, "ci95_low": float(lo), "ci95_high": float(hi)}
    return {"n_images": int(n), "n_boot": n_boot, "boot_seed": seed, "boot_skipped": skipped,
            "metrics": res}


def boot_mean(x) -> dict:
    """Mean over items with a percentile bootstrap 95% CI (2000 resamples of items, seed 12345).
    Moved here unchanged from the Stage 3d / 4 / 5 scripts, which now import it."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(BOOT_SEED)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"value": float(x.mean()), "ci95_low": float(lo), "ci95_high": float(hi), "n": int(len(x))}
