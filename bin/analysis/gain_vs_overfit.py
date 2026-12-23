"""Does the mix help most where fine-tuning overfits most?

    source bin/env.sh; $PY bin/analysis/gain_vs_overfit.py [--probe exp/probe/data.csv]

Per dataset: the probe gap of the adapter views minus that of the frozen layer views (bin/analysis/probe.py: how much
more of what a probe finds on an adapter holds only on the rows it was tuned on), against what the mix gains - K = 4's
error relative to K = 8's, and relative to the head's own TAR entry. Spearman correlation per head, and the two
clouds.
"""
import argparse
from os.path import join

import pandas as pd
from scipy.stats import spearmanr

import common

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--probe", default=join(common.REPO, "exp", "probe", "data.csv"))
parser.add_argument("--enc", default="S")
parser.add_argument("--name", default="gain_vs_overfit")
args = parser.parse_args()
probe = pd.read_csv(args.probe)
probe = probe[probe["enc"] == args.enc].groupby(["dataset", "family"])["gap"].mean().unstack("family").dropna()
probe["probe_gap"] = probe["adapter"] - probe["layer"]
scores, official = common.scores(args.root), common.official()
scores = scores[scores["enc"] == args.enc]
rows = []
for head in common.HEADS:
    sub = scores[scores["head"] == head]
    errors = {k: common.dataset_errors(sub[sub["k"] == k]) for k in (4, 8)}
    tar = common.dataset_errors(official[official["entry"] == f"{common.HEADS[head]} (TAR-{args.enc})"])
    frame = pd.DataFrame({"k4": errors[4], "k8": errors[8], "tar": tar}).join(probe["probe_gap"], how="inner").dropna()
    if not len(frame):
        continue
    frame = frame.assign(head=head, enc=args.enc, gain_over_k8=1 - frame["k4"] / frame["k8"],
                         gain_over_tar=1 - frame["k4"] / frame["tar"])
    rows.append(frame.reset_index())
out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
if not len(out):
    raise SystemExit("no dataset has both a probe gap and the scores")
tests = []
for (head,), frame in out.groupby(["head"]):
    for gain in ("gain_over_k8", "gain_over_tar"):
        rho, p = spearmanr(frame["probe_gap"], frame[gain])
        tests.append(dict(head=head, against=gain, n=len(frame), spearman=rho, p=p))
with pd.option_context("display.float_format", "{:.4g}".format):
    print(pd.DataFrame(tests).to_string(index=False))

heads = sorted(out["head"].unique())
fig, axes = common.figure(2, len(heads), width=2.8, height=2.6, sharex=True)
for column, head in enumerate(heads):
    frame = out[out["head"] == head]
    for row, (gain, label) in enumerate((("gain_over_k8", "against K=8"), ("gain_over_tar", "against TAR"))):
        ax = axes[row][column]
        ax.scatter(frame["probe_gap"], frame[gain] * 100, s=12, color=common.HEAD_COLOR[head], edgecolor="white",
                   linewidth=0.5)
        ax.axhline(0, color=common.INK2, linewidth=0.8)
        rho = spearmanr(frame["probe_gap"], frame[gain]).statistic
        ax.text(0.03, 0.97, f"Spearman {rho:+.2f}", transform=ax.transAxes, va="top", color=common.INK)
        if row == 0:
            ax.set_title(f"{common.HEADS[head]}, {args.enc}", loc="left", color=common.INK)
        if row == 1:
            ax.set_xlabel("probe gap, adapters minus frozen layers")
        if column == 0:
            ax.set_ylabel(f"what K=4 gains {label}, %")
common.save(args.name, out, fig)
