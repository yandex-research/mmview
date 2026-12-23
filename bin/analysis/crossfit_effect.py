"""Cross-fitted adapters: how much of MMView's gain survives when the adapters never saw the head's context rows?

    source bin/env.sh; $PY bin/analysis/crossfit_effect.py

Reads the runs of bin/crossfit.py: per dataset and head, the head reads half H of the fold's training rows as its
context, once with the 8 adapters tuned on H (seen) and once with the pack tuned on the other half (unseen). Only
where the adapters came from differs. Reports, per head: K = 8 seen against unseen (how much the adapters' advantage
comes from having fitted the context rows), and the mix's gain over K = 8 in each condition (does mixing still pay
when the adapters are honest?).
"""
import argparse
import json
from glob import glob
from os.path import basename, dirname, join

import numpy as np
import pandas as pd

import common

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--name", default="crossfit_effect")
args = parser.parse_args()
rows = []
for path in sorted(glob(join(args.root, "xfit", "runs", "*", "*.json"))):
    with open(path) as f:
        result = json.load(f)
    if result.get("status") != "ok":
        continue
    arm = basename(dirname(path))
    head, k = arm.split("-")[0], int(arm.split("-")[1][1:])
    rows.append(dict(head=head, k=k, context=result["context"], adapters=result["adapters"],
                     seen=result["adapters"] == result["context"], dataset=result["dataset"], fold=result["fold"],
                     test_error=result["test_error"], npz=path[:-5] + ".npz"))
runs = pd.DataFrame(rows)
if not len(runs):
    raise SystemExit(f"no cross-fit run under {join(args.root, 'xfit', 'runs')}")
print(f"{len(runs)} runs, {runs['dataset'].nunique()} datasets, heads {sorted(runs['head'].unique())}")
table = runs.pivot_table(index=["head", "dataset", "context"], columns=["k", "seen"], values="test_error")
flat = pd.DataFrame({"k0": table[(0, True)] if (0, True) in table else np.nan,
                     "k4_seen": table.get((4, True)), "k4_unseen": table.get((4, False)),
                     "k8_seen": table.get((8, True)), "k8_unseen": table.get((8, False))}).dropna()
out = flat.assign(adapter_advantage=1 - flat["k8_seen"] / flat["k8_unseen"],
                  mix_gain_seen=1 - flat["k4_seen"] / flat["k8_seen"],
                  mix_gain_unseen=1 - flat["k4_unseen"] / flat["k8_unseen"]).reset_index()
tests = []
for head, frame in out.groupby("head"):
    indexed = frame.set_index("dataset")
    tests.append(dict(head=head, comparison="K=8 seen vs unseen",
                      **common.paired(indexed["k8_seen"], indexed["k8_unseen"])))
    for name, (a, b) in (("mix over K=8, seen", ("k4_seen", "k8_seen")),
                         ("mix over K=8, unseen", ("k4_unseen", "k8_unseen"))):
        tests.append(dict(head=head, comparison=name, **common.paired(indexed[a], indexed[b])))
with pd.option_context("display.width", 220, "display.float_format", "{:.4g}".format):
    print(pd.DataFrame(tests).to_string(index=False))
    print("\nmedian over datasets, as shares:")
    print(out.groupby("head")[["adapter_advantage", "mix_gain_seen", "mix_gain_unseen"]].median())

heads = sorted(out["head"].unique())
fig, axes = common.figure(1, len(heads), width=3.0, height=2.8)
for ax, head in zip(axes[0], heads):
    frame = out[out["head"] == head]
    ax.scatter(frame["mix_gain_unseen"] * 100, frame["mix_gain_seen"] * 100, s=14, color=common.HEAD_COLOR[head],
               edgecolor="white", linewidth=0.5)
    values = np.concatenate([frame["mix_gain_unseen"], frame["mix_gain_seen"]]) * 100
    span = (float(values.min()) - 1, float(values.max()) + 1)
    ax.plot(span, span, color=common.MUTED, linewidth=1)
    ax.axhline(0, color=common.GRID, linewidth=0.8)
    ax.axvline(0, color=common.GRID, linewidth=0.8)
    wins = int((frame["mix_gain_unseen"] > 0).sum())
    ax.set(xlabel="mix gain with cross-fitted adapters, %", ylabel="mix gain with the context's own adapters, %",
           xlim=span, ylim=span)
    ax.set_title(f"{common.HEADS[head]}: the mix still gains on {wins} of {len(frame)}", loc="left", color=common.INK)
common.save(args.name, out, fig)
