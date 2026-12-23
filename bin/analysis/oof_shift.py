"""What cross-fitting does to the training set: how far apart the two packs' embedding spaces are, and whether a head
can tell which pack embedded a row.

    source bin/env.sh; $PY bin/analysis/oof_shift.py [--components 32] [--max_rows 3000]

Cross-fitting the encoder, as stacking does, keeps every training row and embeds each of them with a pack that never
saw it: a row of half 0 reads the pack tuned on half 1 and the other way round. The rows stay honest, but the context
the head reads is then a patchwork of two embedding spaces, and the test rows can only sit in one of them. This script
measures that patchwork directly from the two halves' caches (bin/crossfit.py finetune), with no head and no GPU:

    one_pack       a classifier's AUC for half 0 against half 1, every row embedded by the pack of half 0: the null,
                   where the two groups differ only by the random split, so chance is the honest answer
    cross_fitted   the same classifier on the cross-fitted patchwork, half 0 by pack 1 and half 1 by pack 0: how
                   visible the seam is, in the only arm that is honest about every row
    own_pack       half 0 by pack 0 and half 1 by pack 1, each row by the pack that saw it: the seam of per-part
                   encoders, which memorize their own part as well
    test_foreign   the test rows, embedded by the pack the cross-fitted arm gives them, against the context half that
                   the other pack embedded
    test_matching  the same test rows against the context half that their own pack embedded; the gap to test_foreign
                   is the shift between the head's context and its test rows that cross-fitting introduces

Each AUC is 5-fold cross-validated on a logistic regression over the row's columns, every column's embedding reduced
by PCA as the heads reduce it, with adapter copy --copy, the copy view 0 reads. exp/oof_shift/data.csv.
"""
import argparse
import sys
from os.path import exists, join

import numpy as np
import pandas as pd

import common  # noqa: F401 - puts the repo on the path

sys.path.insert(0, join(common.REPO, "bin"))
from crossfit import SIZE, halves, tuned_cache  # noqa: E402
from multabench.benchmark.load import load_multabench_dataset, split_dataset  # noqa: E402
from multabench.benchmark.splits import SEED  # noqa: E402
from multabench.datasets.all_datasets import MulTaBenchDatasetID  # noqa: E402
from multabench.embeddings.hub import (META_JSON, encoder_inputs, input_values, parse_encoder,  # noqa: E402
                                       read_embeddings)
from multabench.embeddings.jobs import EmbeddingJob  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--name", default="oof_shift")
parser.add_argument("--fold", type=int, default=0)
parser.add_argument("--copy", type=int, default=0, help="the adapter copy to measure, the one view 0 reads")
parser.add_argument("--components", type=int, default=32, help="PCA components per column")
parser.add_argument("--max_rows", type=int, default=3000, help="rows per group, sampled when there are more")
parser.add_argument("--datasets", default=None)
args = parser.parse_args()


def auc(x: np.ndarray, y: np.ndarray) -> float:
    """5-fold cross-validated AUC of a logistic regression that predicts which group a row is in. Chance is 0.5: the
    groups are the same rows under different encoders, or a random split of them, so anything above chance is a
    difference a model fitted on these rows can use."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return float(np.mean(cross_val_score(model, x, y, cv=folds, scoring="roc_auc")))


def features(packs, lookup, pca, rows, pack_of_row: np.ndarray) -> np.ndarray:
    """The rows' embeddings as a head's view sees them: every column's embedding from the pack that row is assigned to,
    reduced by that column's PCA, concatenated."""
    out = []
    for column, keys in lookup.items():
        taken = np.empty((len(rows), packs[0].shape[1]), dtype=np.float32)
        for pack in (0, 1):
            which = pack_of_row == pack
            if which.any():
                taken[which] = packs[pack][keys[rows[which]]]
        out.append(pca[column].transform(taken))
    return np.concatenate(out, axis=1)


def measure(dataset_id: MulTaBenchDatasetID) -> dict:
    from sklearn.decomposition import PCA
    encoder = parse_encoder(tuned_cache(dataset_id))
    job = EmbeddingJob(encoder, dataset_id, SIZE, args.fold)
    paths = [join(args.root, "xfit", "caches", f"h{half}", job.path) for half in (0, 1)]
    if not all(exists(join(path, META_JSON)) for path in paths):
        return {}
    caches = [read_embeddings(path) for path in paths]
    dataset = load_multabench_dataset(dataset_id)
    split = split_dataset(dataset, fold=args.fold, size=SIZE)
    columns = caches[0].meta["features"]
    # The copy's embeddings from both packs, in the first pack's input order, and each row's input per column as an
    # index into them. Every row of the fold is in both caches: a pack is tuned on a half and embeds all of them.
    other = np.array(caches[1].rows(caches[0].inputs, feature="the other half's pack"))
    packs = [caches[0].embeddings[:, args.copy], caches[1].embeddings[other, args.copy]]
    rows_of = pd.concat([split.x_train, split.x_test])
    lookup = {column: np.array(caches[0].rows(
        encoder_inputs(encoder, column, input_values(rows_of, encoder, column)), feature=column))
        for column in columns}
    n_train = len(split.y_train)
    first, second = halves(split.y_train.to_numpy(), dataset.is_cls, args.fold)
    test = np.arange(n_train, n_train + len(split.y_test))
    rng = np.random.default_rng(SEED)
    cap = lambda idx: np.sort(rng.permutation(idx)[:args.max_rows])
    first, second, test = cap(first), cap(second), cap(test)
    pca = {column: PCA(n_components=max(min(args.components, packs[0].shape[1], n_train // 4), 2), random_state=SEED)
           .fit(packs[0][lookup[column][np.concatenate([first, second])]]) for column in columns}

    def group(rows, pack):
        return features(packs, lookup, pca, rows, np.full(len(rows), pack))

    def split_auc(a, b):
        x = np.concatenate([a, b])
        return auc(x, np.concatenate([np.zeros(len(a)), np.ones(len(b))]))

    out = dict(dataset=dataset_id.name, task=dataset_id.name[:3], n_train=n_train, n_test=len(split.y_test),
               n_columns=len(columns), components=int(sum(p.n_components_ for p in pca.values())))
    out["one_pack"] = split_auc(group(first, 0), group(second, 0))
    out["cross_fitted"] = split_auc(group(first, 1), group(second, 0))
    out["own_pack"] = split_auc(group(first, 0), group(second, 1))
    out["test_foreign"] = split_auc(group(test, 0), group(first, 1))
    out["test_matching"] = split_auc(group(test, 0), group(second, 0))
    # How far a row moves between the packs, against how far apart two rows are in one pack: the same seam in distance.
    moved, spread = [], []
    for column in columns:
        rows = lookup[column][np.concatenate([first, second])]
        a, b = packs[0][rows], packs[1][rows]
        moved.append(np.linalg.norm(a - b, axis=1).mean())
        spread.append(np.linalg.norm(a - packs[0][rng.permutation(rows)], axis=1).mean())
    out["moved_over_spread"] = float(np.mean(moved) / max(np.mean(spread), 1e-12))
    return out


names = args.datasets.split(",") if args.datasets else [d.name for d in MulTaBenchDatasetID]
rows = []
for name in names:
    try:
        row = measure(MulTaBenchDatasetID[name])
    except Exception as error:  # noqa: BLE001 - a dataset without both packs, or too small, is skipped and named
        print(f"{name}: {type(error).__name__}: {error}")
        continue
    if row:
        rows.append(row)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
frame = pd.DataFrame(rows)
if not len(frame):
    raise SystemExit(f"no half caches under {join(args.root, 'xfit', 'caches')}")
shift = frame.assign(seam=frame["cross_fitted"] - frame["one_pack"],
                     test_gap=frame["test_foreign"] - frame["test_matching"])
with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
    print("\nmedian over the datasets:")
    print(shift[["one_pack", "cross_fitted", "own_pack", "test_foreign", "test_matching", "seam", "test_gap",
                 "moved_over_spread"]].median())
    print(f"\ncross-fitted AUC above 0.6 on {(shift['cross_fitted'] > 0.6).sum()} of {len(shift)} datasets, "
          f"above 0.9 on {(shift['cross_fitted'] > 0.9).sum()}; the one-pack null above 0.6 on "
          f"{(shift['one_pack'] > 0.6).sum()}")

curves = ["one_pack", "cross_fitted", "own_pack"]
fig, axes = common.figure(1, 2, width=3.2, height=2.6)
ax = axes[0][0]
order = shift.sort_values("cross_fitted").index
for name, colour in zip(curves, (common.MUTED, common.PALETTE[1], common.PALETTE[0])):
    ax.plot(range(len(order)), shift.loc[order, name], linewidth=1.6, color=colour,
            label={"one_pack": "one pack (null)", "cross_fitted": "cross-fitted", "own_pack": "each part's own"}[name])
ax.axhline(0.5, color=common.INK2, linewidth=0.8)
ax.set(xlabel="datasets, ordered by the cross-fitted AUC", ylabel="AUC: which pack embedded the row", ylim=(0.4, 1.02))
ax.set_xticks([])
ax.legend(loc="upper left")
ax.set_title("The seam cross-fitting leaves in the context", loc="left", color=common.INK)
ax = axes[0][1]
ax.scatter(shift["test_matching"], shift["test_foreign"], s=14, color=common.PALETTE[1], edgecolor="white",
           linewidth=0.5)
span = (0.4, 1.02)
ax.plot(span, span, color=common.MUTED, linewidth=1)
ax.set(xlabel="test rows against the matching half", ylabel="test rows against the foreign half", xlim=span, ylim=span)
ax.set_title("The test rows sit in one of the two spaces", loc="left", color=common.INK)
common.save(args.name, shift, fig)
