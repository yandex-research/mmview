"""Run on a GPU with the TabICL 2.0.3 weights: python bin/check_tabicl_views.py."""
import argparse
import sys
from pathlib import Path

import numpy as np
from tabicl import TabICLClassifier, TabICLRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multabench.interfaces.mmview import N_VIEWS, combine, default_members


def max_error(classes, batch_size, device):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(128, 16))
    cls = TabICLClassifier if classes else TabICLRegressor
    y = rng.permutation(np.arange(96) % classes) if classes else rng.normal(size=96)

    def predict(model):
        if classes:
            probs = model.predict_proba(x[96:])
            return probs[:, 1] if classes == 2 else probs
        return model.predict(x[96:])

    def fit():
        return cls(device=device, batch_size=batch_size).fit(x[:96], y)

    whole = predict(fit())
    views, weights = [], []
    for view in range(N_VIEWS):
        with default_members(view, N_VIEWS):
            model = fit()
        weights.append(sum(map(len, model.ensemble_generator_.ensemble_configs_.values())))
        views.append(predict(model))
    return np.max(np.abs(combine(views, weights, bool(classes)) - whole))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    passed = True
    for task, classes in (("binary", 2), ("multiclass", 5), ("many-class", 13), ("regression", 0)):
        single, batched = (max_error(classes, batch_size, args.device) for batch_size in (1, 8))
        print(f"{task}: maximum absolute difference, unbatched {single:.3g}, batched {batched:.3g}", flush=True)
        passed &= single <= 1e-5
    sys.exit(0 if passed else 1)
