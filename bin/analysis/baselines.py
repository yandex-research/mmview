"""MMView at K = 4 against its own model's board entries: frozen, fine-tuned (TAR) and LightTAR encoders.

    source bin/env.sh; $PY bin/analysis/baselines.py [--k 4]

Per head, encoder size and baseline: wins and losses over datasets (mean error over the 6 folds) and over folds, the
median relative error, and paired tests.
"""
import argparse

import pandas as pd

import common

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--k", type=int, default=4)
args = parser.parse_args()
scores, official = common.scores(args.root), common.official()
ours = scores[scores["k"] == args.k]
groups = [(head, enc) for enc in ("S", "L") for head in common.HEADS
          if len(ours[(ours["head"] == head) & (ours["enc"] == enc)])]
kinds = ("Frozen", "TAR", "LightTAR")
rows, tests = [], []
fig, axes = common.figure(len(kinds), len(groups), width=2.4, height=2.0, sharey=True)
for column, (head, enc) in enumerate(groups):
    sub = ours[(ours["head"] == head) & (ours["enc"] == enc)]
    mine, mine_folds = common.dataset_errors(sub), sub.set_index(["dataset", "fold"])["test_error"]
    for row, kind in enumerate(kinds):
        entry = f"{common.HEADS[head]} ({kind}-{enc})"
        base = official[official["entry"] == entry]
        theirs, their_folds = common.dataset_errors(base), base.set_index(["dataset", "fold"])["test_error"]
        tests.append(dict(head=head, enc=enc, against=entry, **common.paired(mine, theirs),
                          **{f"fold_{name}": value for name, value in common.paired(mine_folds, their_folds).items()}))
        rows.append(pd.DataFrame({"mmview": mine, "baseline": theirs}).dropna().reset_index()
                    .assign(head=head, enc=enc, k=args.k, against=entry))
        common.gap_panel(axes[row][column], mine, theirs, f"{common.HEADS[head]}, {enc}" if row == 0 else "")
    axes[-1][column].set_xlabel("datasets, sorted")
for row, kind in zip(axes, kinds):
    row[0].set_ylabel(f"error of K={args.k} against {kind}, %")
with pd.option_context("display.width", 220, "display.float_format", "{:.4g}".format):
    print(pd.DataFrame(tests).to_string(index=False))
common.save(f"baselines-k{args.k}", pd.concat(rows, ignore_index=True), fig)
