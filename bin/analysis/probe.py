"""Does fine-tuning fit the training rows' patterns? A linear probe on each view's embeddings, scored on the rows it
was fitted on and on the test rows.

    source bin/env.sh; $PY bin/analysis/probe.py [--enc S] [--jobs 8] [--datasets a,b]

CPU, reads the caches, no run needed. Per dataset, fold and view: the view's embeddings of the tuned columns, reduced
as a run reduces them (standardize, then PCA-30 per column, fitted on the fold's training rows), a ridge or logistic
probe fitted on the training rows, and its score on those same rows minus its score on the test rows. The gap is how
much of what the probe found holds only on the rows the encoder was tuned on. Score: 1 - error, the board's error
(1 - AUC, log loss, RMSE over sd(y)), so a larger gap is always more overfitting.

Views are the 8 adapters and, for the frozen reference, the 8 (text) or 2 (image) frozen layers. Writes one row per
dataset, fold and view.
"""
import argparse
import os
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import common
from multabench.benchmark.load import load_multabench_dataset, split_dataset  # noqa: E402
from multabench.benchmark.splits import SEED, Size  # noqa: E402
from multabench.datasets.all_datasets import Modality, MulTaBenchDatasetID, dataset_modality  # noqa: E402
from multabench.embeddings.hub import (download_embeddings, encoder_inputs, input_values,  # noqa: E402
                                       read_embeddings)
from multabench.interfaces.constants import MMViewCache  # noqa: E402
from multabench.interfaces.mmview import CACHES, N_VIEWS  # noqa: E402
from multabench.encoders.constants import ImageEncoder, TextEncoder  # noqa: E402

ENCODERS = {"S": (TextEncoder.E5_SMALL, ImageEncoder.DINO_SMALL),
            "L": (TextEncoder.E5_LARGE, ImageEncoder.DINO_LARGE)}


def features(cache, x, encoder: MMViewCache, slot: int, train: int) -> np.ndarray:
    """The view's embeddings of every tuned column, each standardized and reduced to 30 components fitted on the
    first `train` rows, as a run reduces a column's embeddings."""
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    columns = []
    for col in cache.meta["features"]:
        rows = cache.lookup(encoder_inputs(encoder, col, input_values(x, encoder, col)), feature=col)[:, slot]
        reduce = make_pipeline(StandardScaler(), PCA(n_components=min(30, *rows.shape), random_state=SEED))
        columns.append(reduce.fit(rows[:train]).transform(rows))
    return np.concatenate(columns, axis=1)


def probe_scores(features_: np.ndarray, y: np.ndarray, train: int, is_cls: bool) -> tuple:
    """(score on the fitted rows, score on the test rows), as 1 - the board's error."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(features_[:train])
    x_train, x_test = scaler.transform(features_[:train]), scaler.transform(features_[train:])
    y_train, y_test = y[:train], y[train:]
    if is_cls:
        model = LogisticRegression(C=1.0, max_iter=2000).fit(x_train, y_train)
        predict = lambda rows: model.predict_proba(rows)
        task = "BIN" if len(model.classes_) == 2 else "MUL"
        if task == "BIN":
            predict = lambda rows: model.predict_proba(rows)[:, 1]
    else:
        model = Ridge(alpha=1.0).fit(x_train, y_train)
        predict, task = model.predict, "REG"
        y_train, y_test = y_train / (np.std(y) or 1.0), y_test / (np.std(y) or 1.0)
        scale = np.std(y) or 1.0
        return (1 - common.error(task, y_train, predict(x_train) / scale),
                1 - common.error(task, y_test, predict(x_test) / scale))
    return 1 - common.error(task, y_train, predict(x_train)), 1 - common.error(task, y_test, predict(x_test))


def dataset_job(job):
    name, enc, folds = job
    try:
        dataset_id = MulTaBenchDatasetID[name]
        modality = dataset_modality(dataset_id)
        text, image = ENCODERS[enc]
        encoder = text if modality == Modality.TEXT else image
        layers, adapters = CACHES[encoder]
        dataset = load_multabench_dataset(dataset_id, with_image_files=False)
        caches = os.environ["MULTABENCH_MMVIEW_CACHES"]
        layer_cache = read_embeddings(download_embeddings(layers, dataset_id, data_dir=caches))
        rows = []
        for fold in folds:
            split = split_dataset(dataset, fold=fold, size=Size.TEN_K)
            x = pd.concat([split.x_train, split.x_test])
            y = pd.concat([split.y_train, split.y_test]).to_numpy()
            train = len(split.x_train)
            if dataset.is_cls:
                y = pd.factorize(y)[0]
            adapter_cache = read_embeddings(download_embeddings(adapters, dataset_id, size=Size.TEN_K, fold=fold,
                                                                data_dir=caches))
            for family, cache, encoder_, slots in (("adapter", adapter_cache, adapters, range(N_VIEWS)),
                                                   ("layer", layer_cache, layers,
                                                    range(layer_cache.embeddings.shape[1]))):
                for slot in slots:
                    fitted, held_out = probe_scores(features(cache, x, encoder_, slot, train), y, train, dataset.is_cls)
                    rows.append(dict(dataset=name, enc=enc, fold=fold, family=family, slot=slot, task=name[:3],
                                     fitted_score=fitted, test_score=held_out, gap=fitted - held_out))
        return pd.DataFrame(rows), f"{name}: {len(rows)} probes"
    except Exception:  # noqa: BLE001 - one dataset's failure must not stop the sweep
        return pd.DataFrame(), f"{name} FAILED {traceback.format_exc()[-400:]}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--enc", default="S")
    parser.add_argument("--folds", default="0,1,2,3,4,5")
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--name", default="probe")
    args = parser.parse_args()
    names = args.datasets.split(",") if args.datasets else [d.name for d in MulTaBenchDatasetID]
    jobs = [(name, args.enc, [int(f) for f in args.folds.split(",")]) for name in names]
    frames = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for frame, line in pool.map(dataset_job, jobs):
            print(line, flush=True)
            frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    if not len(out):
        raise SystemExit("no probe ran")
    with pd.option_context("display.float_format", "{:.4f}".format):
        print("probe score on the fitted rows minus on the test rows, median over dataset folds:")
        print(out.groupby(["family"])[["fitted_score", "test_score", "gap"]].median())

    fig, axes = common.figure(1, 2, width=3.2, height=2.8)
    ax = axes[0][0]
    per_dataset = out.groupby(["dataset", "family"])["gap"].mean().unstack("family").dropna()
    ax.scatter(per_dataset["layer"], per_dataset["adapter"], s=14, color=common.PALETTE[0], edgecolor="white",
               linewidth=0.5)
    limit = float(np.nanmax(per_dataset.to_numpy())) * 1.05
    ax.plot([0, limit], [0, limit], color=common.MUTED, linewidth=1)
    ax.set(xlabel="frozen layer views", ylabel="adapter views", xlim=(0, limit), ylim=(0, limit))
    wins = int((per_dataset["adapter"] > per_dataset["layer"]).sum())
    ax.set_title(f"Probe gap, fitted minus test score\nlarger for the adapters on {wins} of {len(per_dataset)} datasets",
                 loc="left", color=common.INK)
    ax = axes[0][1]
    for family, colour in (("adapter", common.PALETTE[1]), ("layer", common.PALETTE[2])):
        sub = out[out["family"] == family].groupby("slot")["gap"].median()
        ax.plot(sub.index, sub.values, marker="o", markersize=4, color=colour,
                label=f"{family} views" if family == "adapter" else "frozen layer views")
    ax.set(xlabel="view", ylabel="probe gap, median over dataset folds")
    ax.set_title("Per view", loc="left", color=common.INK)
    ax.legend(loc="best")
    common.save(args.name, out, fig)
