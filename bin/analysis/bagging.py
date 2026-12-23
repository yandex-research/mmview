"""Why the mix wins: an ensemble's error is its members' mean error minus their diversity.

    source bin/env.sh; $PY bin/analysis/bagging.py [--enc S]

With residual r_i of member i (probabilities minus the one-hot label, or the regression error over sd(y)), the
ensemble's error is exactly

    ||mean_i r_i||^2  =  mean_i ||r_i||^2  -  (1 / 2 n^2) sum_i sum_j ||r_i - r_j||^2
     ensemble error         mean member error              diversity

for the Brier score and the MSE. Per dataset fold it reports both terms for the 8 adapter views (K = 8), the 8 frozen
layer views (K = 0) and the 4 + 4 mix, so the mix's gain over the adapters splits into how much its mean member got
worse and how much more its members disagree. (For TabICLv2 the error here is its predictions' Brier score, not the
log loss the board scores.)
"""
import argparse

import numpy as np
import pandas as pd

import common

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--enc", default="S")
parser.add_argument("--name", default="bagging")
args = parser.parse_args()
runs = common.runs(args.root)
runs = runs[runs["enc"] == args.enc]


def terms(members: np.ndarray) -> dict:
    """The ensemble's error, its members' mean error and their diversity; the first is the second minus the third."""
    flat = members.reshape(len(members), -1)
    mean_member = float((flat ** 2).sum(1).mean())
    distances = ((flat[:, None] - flat[None]) ** 2).sum(-1)
    diversity = float(distances.sum() / (2 * len(flat) ** 2))
    return dict(error=float((flat.mean(0) ** 2).sum()), mean_member=mean_member, diversity=diversity)


rows = []
for head, enc, dataset, fold in common.cells(runs, ks=(0, 4, 8)):
    cell = common.cell(runs, head, enc, dataset, fold)
    residual = lambda slots: (common.residuals(cell["task"], cell["y_true"], common.members(cell, slots))
                              / np.sqrt(len(cell["y_true"])))
    # The views weigh equally here: each is one member of its head's default 8-member ensemble.
    arms = {name: terms(residual(slots)) for name, slots in (("adapters", range(8)), ("layers", []),
                                                             ("mix", range(4)))}
    row = dict(head=head, enc=enc, dataset=dataset, fold=fold, task=cell["task"])
    for arm, value in arms.items():
        row.update({f"{arm}_{name}": v for name, v in value.items()})
    scale = arms["adapters"]["error"]
    row.update(gain_mix=(arms["adapters"]["error"] - arms["mix"]["error"]) / scale,
               cost_mean_member=(arms["mix"]["mean_member"] - arms["adapters"]["mean_member"]) / scale,
               gain_diversity=(arms["mix"]["diversity"] - arms["adapters"]["diversity"]) / scale)
    rows.append(row)
out = pd.DataFrame(rows)
if not len(out):
    raise SystemExit("no dataset fold has saved views for K = 0, 4 and 8")
closes = (out["mix_mean_member"] - out["mix_diversity"] - out["mix_error"]).abs().max()
print(f"the identity closes to {closes:.1e} (absolute, on the mix)")
per_dataset = out.groupby(["head", "dataset"])[["gain_mix", "cost_mean_member", "gain_diversity"]].mean()
with pd.option_context("display.float_format", "{:+.4f}".format):
    print("the mix against the 8 adapters, as shares of the adapters' error, median over datasets:")
    print(per_dataset.groupby("head").median())

heads = sorted(per_dataset.index.get_level_values("head").unique())
fig, axes = common.figure(1, len(heads), width=3.2, height=2.8)
for ax, head in zip(axes[0], heads):
    sub = per_dataset.loc[head] * 100
    ax.scatter(sub["gain_diversity"], sub["cost_mean_member"], s=14, color=common.HEAD_COLOR[head],
               edgecolor="white", linewidth=0.5)
    # On the diagonal the two cancel and the mix is no better than the adapters; below it the mix wins.
    low = float(np.nanmin(sub[["gain_diversity", "cost_mean_member"]].to_numpy()))
    high = float(np.nanmax(sub[["gain_diversity", "cost_mean_member"]].to_numpy()))
    pad = max(high - low, 1e-6) * 0.08
    span = (min(low, 0) - pad, max(high, 0) + pad)
    ax.plot(span, span, color=common.MUTED, linewidth=1)
    ax.axhline(0, color=common.GRID, linewidth=0.8)
    ax.text(span[1], span[1], "no gain ", color=common.MUTED, ha="right", va="bottom", fontsize=7)
    ax.set(xlabel="extra diversity, % of the adapters' error", ylabel="worse mean member, same units",
           xlim=span, ylim=span)
    wins = int((sub["gain_diversity"] > sub["cost_mean_member"]).sum())
    ax.set_title(f"{common.HEADS[head]}: the mix wins on {wins} of {len(sub)}\n(below the line: the mix is better)",
                 loc="left", color=common.INK)
common.save(args.name, out, fig)
