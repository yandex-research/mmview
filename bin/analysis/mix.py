"""Does the mix beat either family alone? K = 4 against K = 0 (frozen layers only) and K = 8 (adapters only).

    source bin/env.sh; $PY bin/analysis/mix.py

K = 4 and K = 8 share views 0-3 (the same adapters); views 4-7 are frozen layers in one and 4 more adapters in the
other, so K = 4 against K = 8 is the swap control. Per head and encoder size: wins and losses over datasets (mean
error over the 6 folds) and over folds, the median relative error, and paired tests.
"""
import argparse

import pandas as pd

import common

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
args = parser.parse_args()
scores = common.scores(args.root)
scores = scores[scores["k"].isin([0, 4, 8])]
groups = [(head, enc) for enc in ("S", "L") for head in common.HEADS
          if len(scores[(scores["head"] == head) & (scores["enc"] == enc)])]
rows, tests = [], []
fig, axes = common.figure(2, len(groups), width=2.4, height=2.0, sharey=True)
for column, (head, enc) in enumerate(groups):
    sub = scores[(scores["head"] == head) & (scores["enc"] == enc)]
    by_k = {k: sub[sub["k"] == k] for k in (0, 4, 8)}
    datasets = pd.DataFrame({f"k{k}": common.dataset_errors(by_k[k]) for k in by_k})
    folds = pd.DataFrame({f"k{k}": by_k[k].set_index(["dataset", "fold"])["test_error"] for k in by_k})
    rows.append(datasets.reset_index().assign(head=head, enc=enc))
    for row, other in enumerate((0, 8)):
        tests.append(dict(head=head, enc=enc, against=f"K={other}", **common.paired(datasets["k4"], datasets[f"k{other}"]),
                          **{f"fold_{name}": value
                             for name, value in common.paired(folds["k4"], folds[f"k{other}"]).items()}))
        common.gap_panel(axes[row][column], datasets["k4"], datasets[f"k{other}"],
                         f"{common.HEADS[head]}, {enc}" if row == 0 else "")
    axes[1][column].set_xlabel("datasets, sorted")
for row, other in zip(axes, (0, 8)):
    row[0].set_ylabel(f"error of K=4 against K={other}, %")
with pd.option_context("display.width", 220, "display.float_format", "{:.4g}".format):
    print(pd.DataFrame(tests).to_string(index=False))
common.save("mix", pd.concat(rows, ignore_index=True)[["head", "enc", "dataset", "k0", "k4", "k8"]], fig)
