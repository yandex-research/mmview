"""Which rows each family gets wrong: do the frozen views catch rows every adapter misses?

    source bin/env.sh; $PY bin/analysis/rows.py [--enc S]

Per dataset fold, from saved views at K = 8 (adapters), K = 4 (mix) and K = 0 (frozen layers), with each family
pooled as its head pools its members. Classification: the four regimes of top-label correctness (both right, only the
adapters wrong, only the layers wrong, both wrong), and of the rows every adapter view gets wrong, the share some
frozen view gets right. Regression: the correlation of the two families' per-row errors, and the share of the total
error gap that falls in the decile where they disagree most. Both: the share of rows where the mix beats both.
"""
import argparse

import numpy as np
import pandas as pd

import common

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--enc", default="S")
parser.add_argument("--name", default="rows")
args = parser.parse_args()
runs = common.runs(args.root)
runs = runs[runs["enc"] == args.enc]
rows = []
for head, enc, dataset, fold in common.cells(runs, ks=(0, 4, 8)):
    cell = common.cell(runs, head, enc, dataset, fold)
    task, y = cell["task"], cell["y_true"]
    families = {"adapters": np.stack([cell["adapter"][v] for v in range(8)]),
                "layers": np.stack([cell["layer"][(v, v)] for v in range(8)])}
    pooled = {name: common.combine(views, cell["weights"], cell["geometric"]) for name, views in families.items()}
    pooled["mix"] = common.pooled(cell, range(4))
    squared = {name: (common.residuals(task, y, p) ** 2).sum(-1) for name, p in pooled.items()}
    row = dict(head=head, enc=enc, dataset=dataset, fold=fold, task=task, n_test=len(y),
               mix_best=float(((squared["mix"] < squared["adapters"]) & (squared["mix"] < squared["layers"])).mean()))
    if task == "REG":
        row.update(error_correlation=float(np.corrcoef(squared["adapters"], squared["layers"])[0, 1]))
        gap = squared["adapters"] - squared["layers"]
        disagreement = (pooled["adapters"] - pooled["layers"]) ** 2
        worst = disagreement >= np.quantile(disagreement, 0.9)
        row.update(gap_in_worst_decile=float(np.abs(gap[worst]).sum() / max(np.abs(gap).sum(), 1e-12)))
    else:
        right = {name: common.probabilities(task, p).argmax(-1) == y.astype(int) for name, p in pooled.items()}
        a, l = right["adapters"], right["layers"]
        row.update(both_right=float((a & l).mean()), only_adapters_wrong=float((~a & l).mean()),
                   only_layers_wrong=float((a & ~l).mean()), both_wrong=float((~a & ~l).mean()))
        every_adapter_wrong = ~(common.probabilities(task, families["adapters"]).argmax(-1) == y.astype(int)).any(0)
        some_layer_right = (common.probabilities(task, families["layers"]).argmax(-1) == y.astype(int)).any(0)
        row.update(rows_every_adapter_misses=float(every_adapter_wrong.mean()),
                   caught_by_a_frozen_view=float(some_layer_right[every_adapter_wrong].mean())
                   if every_adapter_wrong.any() else np.nan)
    rows.append(row)
out = pd.DataFrame(rows)
if not len(out):
    raise SystemExit("no dataset fold has saved views for K = 0, 4 and 8")
cls = out[out["task"] != "REG"]
with pd.option_context("display.width", 220, "display.float_format", "{:.4f}".format):
    if len(cls):
        print("classification, median over dataset folds:")
        print(cls.groupby("head")[["both_right", "only_adapters_wrong", "only_layers_wrong", "both_wrong",
                                   "rows_every_adapter_misses", "caught_by_a_frozen_view", "mix_best"]].median())
    reg = out[out["task"] == "REG"]
    if len(reg):
        print("regression, median over dataset folds:")
        print(reg.groupby("head")[["error_correlation", "gap_in_worst_decile", "mix_best"]].median())

heads = sorted(out["head"].unique())
fig, axes = common.figure(1, 1 + len(heads), width=3.0, height=2.8)
ax = axes[0][0]
if len(cls):
    share = cls.groupby("head")["caught_by_a_frozen_view"].median() * 100
    ax.bar(range(len(share)), share.values, width=0.6, color=[common.HEAD_COLOR[h] for h in share.index])
    for x, value in enumerate(share.values):
        ax.text(x, value, f"{value:.0f}%", ha="center", va="bottom", color=common.INK)
    ax.set(xticks=range(len(share)), xticklabels=[common.HEADS[h] for h in share.index],
           ylabel="rows every adapter misses that a frozen view gets right, %")
    ax.grid(axis="x", visible=False)
ax.set_title(f"What the frozen views catch, {args.enc}", loc="left", color=common.INK)
for ax, head in zip(axes[0][1:], heads):
    sub = out[(out["head"] == head) & (out["task"] != "REG")]
    if not len(sub):
        continue
    ax.scatter(sub["only_adapters_wrong"] * 100, sub["only_layers_wrong"] * 100, s=12,
               color=common.HEAD_COLOR[head], edgecolor="white", linewidth=0.5)
    limit = float(np.nanmax(sub[["only_adapters_wrong", "only_layers_wrong"]].to_numpy())) * 105 or 1.0
    ax.plot([0, limit], [0, limit], color=common.MUTED, linewidth=1)
    ax.set(xlabel="rows only the adapters get wrong, %", ylabel="rows only the frozen layers get wrong, %",
           xlim=(0, limit), ylim=(0, limit))
    ax.set_title(f"{common.HEADS[head]}: where the families differ", loc="left", color=common.INK)
common.save(args.name, out, fig)
