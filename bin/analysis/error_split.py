"""Where an adapter view's error goes, and what averaging views removes.

    source bin/env.sh; $PY bin/analysis/error_split.py [--enc S]

Reads saved views for frozen layers (K = 0), the mix (K = 4) and adapters (K = 8). Residuals are the probabilities minus the one-hot label, or the regression error over sd(y), so a view's
error is the mean squared norm of its residual and an average of views has the error of the average residual
(exactly, for the Brier score and the MSE; for TabICLv2's pooling this is the Brier score of its predictions, not its
log loss). Writing G for the mean inner product of two views' residuals, with a = G(adapter, itself),
c_AA the mean over distinct adapter pairs, c_AL over adapter-layer pairs, l and c_LL likewise for the layers:

    common          c_AL / a    the part every view shares, which no averaging removes
    adapter-shared  (c_AA - c_AL) / a    shared by the adapters alone: what fine-tuning added
    adapter-only    (a - c_AA) / a       one adapter's own, which averaging the 8 removes 7/8 of
    frozen-shared   (c_LL - c_AL) / a    shared by the frozen layers alone
    frozen-only     (l - c_LL) / a

and the measured gains of averaging: 8 adapters over 1, and the 4 + 4 mix over 8 adapters.
"""
import argparse

import numpy as np
import pandas as pd

import common

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--enc", default="S")
parser.add_argument("--name", default="error_split")
args = parser.parse_args()
runs = common.runs(args.root)
runs = runs[runs["enc"] == args.enc]
rows = []
for head, enc, dataset, fold in common.cells(runs, ks=(0, 4, 8)):
    cell = common.cell(runs, head, enc, dataset, fold)
    adapters = common.residuals(cell["task"], cell["y_true"], common.members(cell, range(8)))
    layers = common.residuals(cell["task"], cell["y_true"], common.members(cell, []))
    # The 4 + 4 mix of the official K = 4 run: adapters in slots 0-3, the top frozen layers in slots 4-7.
    mix = common.residuals(cell["task"], cell["y_true"], common.members(cell, range(4)))
    both = np.concatenate([adapters, layers, mix]).reshape(24, -1)
    gram = both @ both.T / adapters.shape[1]
    A, L, M = slice(0, 8), slice(8, 16), slice(16, 24)
    mean_off = lambda block: float((block.sum() - np.trace(block)) / (len(block) * (len(block) - 1)))
    a, l = float(np.mean(np.diag(gram)[A])), float(np.mean(np.diag(gram)[L]))
    c_aa, c_ll, c_al = mean_off(gram[A, A]), mean_off(gram[L, L]), float(gram[A, L].mean())
    group = lambda members: float(gram[np.ix_(members, members)].sum() / len(members) ** 2)
    rows.append(dict(head=head, enc=enc, dataset=dataset, fold=fold, task=cell["task"], one_adapter=a, one_layer=l,
                     common=c_al / a, adapter_shared=(c_aa - c_al) / a, adapter_only=(a - c_aa) / a,
                     frozen_shared=(c_ll - c_al) / a, frozen_only=(l - c_ll) / a,
                     gain_8_adapters=(a - group(range(8))) / a,
                     gain_8_adapters_predicted=(a - c_aa) * (1 - 1 / 8) / a,
                     gain_mix_over_8=(group(range(8)) - group(range(16, 24))) / a))
out = pd.DataFrame(rows)
if not len(out):
    raise SystemExit("no dataset fold has saved views for K = 0, 4 and 8")
parts = ["common", "adapter_shared", "adapter_only", "frozen_shared", "frozen_only"]
per_dataset = out.groupby(["head", "dataset"])[parts + ["gain_8_adapters", "gain_8_adapters_predicted",
                                                        "gain_mix_over_8"]].mean()
with pd.option_context("display.width", 220, "display.float_format", "{:+.4f}".format):
    print("shares of one adapter view's error, median over datasets:")
    print(per_dataset.groupby("head").median().T)

heads = sorted(per_dataset.index.get_level_values("head").unique())
fig, axes = common.figure(1, 1 + len(heads), width=3.0, height=2.8)
# The common part is ~90% of an adapter's error and no averaging touches it, so the panel shows the rest, which
# averaging does touch: a grouped bar per part, one colour per head (the parts are the x axis, not a stack).
ax, rest = axes[0][0], parts[1:]
labels = {"adapter_shared": "adapters\nshare", "adapter_only": "one\nadapter",
          "frozen_shared": "layers\nshare", "frozen_only": "one\nlayer"}
width = 0.8 / len(heads)
for i, head in enumerate(heads):
    height = np.array([per_dataset.loc[head, part].median() * 100 for part in rest])
    x = np.arange(len(rest)) + (i - (len(heads) - 1) / 2) * width
    ax.bar(x, height, width=width * 0.92, color=common.HEAD_COLOR[head], label=common.HEADS[head])
    for xi, h in zip(x, height):
        ax.text(xi, h, f"{h:.1f}", ha="center", va="bottom", color=common.INK, fontsize=7)
shares = ", ".join(f"{common.HEADS[head]} {per_dataset.loc[head, 'common'].median() * 100:.0f}%"
                   for head in heads)
ax.set(xticks=range(len(rest)), xticklabels=[labels[part] for part in rest],
       ylabel="share of one adapter view's error, %", ylim=(0, max(7.0, ax.get_ylim()[1] * 1.35)))
ax.set_title(f"The error averaging can remove, {args.enc}", loc="left", color=common.INK)
ax.text(0.5, 0.99, f"the rest is common to every view: {shares}", transform=ax.transAxes, ha="center", va="top",
        color=common.INK2, fontsize=7)
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.93))
ax.grid(axis="x", visible=False)
for ax, head in zip(axes[0][1:], heads):
    sub = per_dataset.loc[head]
    ax.scatter(sub["gain_8_adapters_predicted"] * 100, sub["gain_8_adapters"] * 100, s=12,
               color=common.HEAD_COLOR[head], edgecolor="white", linewidth=0.5)
    limit = float(max(sub["gain_8_adapters_predicted"].max(), sub["gain_8_adapters"].max()) * 100) * 1.05
    ax.plot([0, limit], [0, limit], color=common.MUTED, linewidth=1)
    ax.set(xlabel="predicted: 7/8 of the adapter-only part, %", ylabel="measured gain of 8 adapters over 1, %")
    ax.set_title(f"{common.HEADS[head]}: averaging 8 adapters", loc="left", color=common.INK)
common.save(args.name, out, fig)
