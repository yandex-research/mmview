"""The K curve, and whether the official choice of which views are adapters is a typical one.

    source bin/env.sh; $PY bin/analysis/k_curve.py [--enc S] [--folds 6]

Measured, three heads: the error at each K = 0..8 relative to K = 0, per dataset (mean over its folds).
From the saved views, TabPFN-3.5 and TabICLv2: every one of the 256 choices of adapter slots, the frozen slots reading
the layers from the top down in slot order (common.pooled) - each is a run nobody made, its views taken from the K
runs where that slot read those embeddings. The official run at K is the choice of slots 0..K-1, and is checked
against its own saved predictions. Per dataset fold: the official K = 4 among the 70 choices of 4 slots.
Writes data.csv (the 70 choices per fold) and curve.csv (per head, dataset and K: measured, and the mean over choices).
"""
import argparse
import itertools
from os.path import join

import numpy as np
import pandas as pd

import common

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--enc", default="S")
parser.add_argument("--folds", type=int, default=6)
parser.add_argument("--name", default="k_curve")
args = parser.parse_args()
ks = list(range(common.N_VIEWS + 1))
scores = common.scores(args.root)
scores = scores[scores["enc"] == args.enc]
measured = []
for head in common.HEADS:
    by_k = pd.DataFrame({k: common.dataset_errors(scores[(scores["head"] == head) & (scores["k"] == k)], args.folds)
                         for k in ks}).dropna()
    measured.append(by_k.div(by_k[0], axis=0).stack().rename("relative").rename_axis(["dataset", "k"]).reset_index()
                    .assign(head=head, kind="measured"))
measured = pd.concat(measured, ignore_index=True)

runs = common.runs(args.root)
runs = runs[runs["enc"] == args.enc] if len(runs) else runs
choices, by_choice, rebuilt = [], [], []
subsets = [slots for k in ks for slots in itertools.combinations(range(common.N_VIEWS), k)]
for head, enc, dataset, fold in (common.cells(runs, ks=ks) if len(runs) else []):
    cell = common.cell(runs, head, enc, dataset, fold)
    errors = {slots: common.error(cell["task"], cell["y_true"], common.pooled(cell, slots)) for slots in subsets}
    # A view is saved by every run whose K puts that slot on those embeddings; rebuilding the run at K from them
    # should give back its own predictions. It does for TabPFN-3.5; TabICLv2's inference picks where to keep its
    # largest tensor from the memory free at the time, so its views move a little between runs, and this is how much
    # of that reaches a rebuilt run's error.
    rebuilt += [dict(head=head, dataset=dataset, fold=fold, k=k,
                     measured=common.error(cell["task"], cell["y_true"], cell["y_pred"][k]), rebuilt=errors[tuple(range(k))])
                for k in ks]
    four = np.array([errors[slots] for slots in subsets if len(slots) == 4])
    official = errors[(0, 1, 2, 3)]
    choices.append(dict(head=head, enc=enc, dataset=dataset, fold=fold, official=official, best=four.min(),
                        median=float(np.median(four)), worst=four.max(), better=float((four < official).mean())))
    by_choice += [dict(head=head, dataset=dataset, fold=fold, k=k,
                       error=float(np.mean([errors[slots] for slots in subsets if len(slots) == k]))) for k in ks]
choices = pd.DataFrame(choices)
rebuilt = pd.DataFrame(rebuilt)
if len(rebuilt):
    gap = (rebuilt["rebuilt"] - rebuilt["measured"]).abs() / rebuilt["measured"].abs().clip(lower=1e-12)
    print("official runs rebuilt from saved views, their error against the run's own, relative:")
    print(pd.concat([rebuilt, gap.rename("relative")], axis=1).groupby("head")["relative"]
          .agg(["count", "median", "max"]).to_string(float_format="{:.2e}".format))
curve = measured
if len(by_choice):
    means = pd.DataFrame(by_choice).groupby(["head", "dataset", "k"])["error"].mean().unstack("k")
    curve = pd.concat([measured, means.div(means[0], axis=0).stack().rename("relative").reset_index()
                       .assign(kind="mean over choices")], ignore_index=True)

heads = [head for head in ("tabpfn3p5", "iclv2") if len(choices) and (choices["head"] == head).any()]
fig, axes = common.figure(1, 1 + len(heads), width=3.0, height=2.6)
ax = axes[0][0]
for head in common.HEADS:
    line = measured[measured["head"] == head].groupby("k")["relative"].median()
    if len(line):
        ax.plot(line.index, (line - 1) * 100, color=common.HEAD_COLOR[head], marker="o", markersize=4,
                label=f"{common.HEADS[head]} ({measured[measured['head'] == head]['dataset'].nunique()} datasets)")
ax.axhline(0, color=common.INK2, linewidth=0.8)
ax.set(xlabel="K, adapter views of 8", ylabel="error against K=0, median over datasets, %", xticks=ks)
ax.set_title(f"Measured, {args.enc} encoders", loc="left", color=common.INK)
ax.legend(loc="lower left")
for ax, head in zip(axes[0][1:], heads):
    sub = choices[choices["head"] == head]
    ax.hist(sub["better"] * 100, bins=np.linspace(0, 100, 11), color=common.HEAD_COLOR[head], rwidth=0.9)
    ax.set(xlabel="choices of 4 slots beating the official one, %", ylabel="dataset folds", xlim=(0, 100))
    ax.set_title(f"{common.HEADS[head]}: median {sub['better'].median() * 100:.0f}% of 70", loc="left", color=common.INK)
with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
    print("error against K=0, median over datasets:")
    print(curve.groupby(["kind", "head", "k"])["relative"].median().unstack("k"))
    if len(choices):
        print("the official K=4 among the 70 choices, per dataset fold: share of choices with a lower error")
        print(choices.groupby("head")["better"].describe()[["count", "mean", "25%", "50%", "75%"]])
out = common.save(args.name, choices, fig)
curve.to_csv(join(out, "curve.csv"), index=False, float_format="%.8g")
if len(rebuilt):
    rebuilt.to_csv(join(out, "rebuilt.csv"), index=False, float_format="%.8g")
