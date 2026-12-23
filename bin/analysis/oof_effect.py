"""Cross-fitting the encoder over the whole training set: honest about every row, and shifted inside the context.

    source bin/env.sh; $PY bin/analysis/oof_effect.py

The arms are the --context both runs of bin/crossfit.py, every one of them fitted on all of the fold's training rows
and scored on the same test rows, so they differ only in what embeds a row:

    frozen       K = 0: the frozen layers, which no fine-tune touched
    one_pack     K = 8 with one half's pack for every row, the half it was tuned on included (--adapters 0 and 1)
    cross_fit    K = 8 with the cross-fitted pair, each row read by the pack tuned on the other half (--adapters oof)
    own_pack     K = 8 with the fold's own pack, tuned on all of the context, which is the board's MMView8
    mix          K = 4 with the fold's own pack, which is the board's MMView4, the paper's recommendation

one_pack and cross_fit are tuned on the same rows by the same recipe and read the same test embeddings; cross_fit
replaces the half of the context that its pack had memorized with the other pack's honest embeddings of those rows.
What it gains is the memorization of Sec. 3 of the paper; what it pays is a context that spans two embedding spaces,
which bin/analysis/oof_shift.py measures without a head. The script reports the trade between the two, and whether
the datasets with the wider seam are the ones where cross-fitting loses.
"""
import argparse
import json
import re
from glob import glob
from os.path import basename, dirname, exists, join

import numpy as np
import pandas as pd

import common

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--name", default="oof_effect")
parser.add_argument("--fold", type=int, default=0)
parser.add_argument("--shift", default=join(common.REPO, "exp", "oof_shift", "data.csv"))
args = parser.parse_args()

ARM = re.compile(r"^(?P<head>[a-z0-9p]+)-k(?P<k>\d)-ctx(?P<ctx>0|1|both)(?:-ad(?P<ad>0|1|oof|all))?(?:-t(?P<t>\S+))?$")
rows = []
for path in sorted(glob(join(args.root, "xfit", "runs", "*", "*.json"))):
    match = ARM.match(basename(dirname(path)))
    with open(path) as f:
        result = json.load(f)
    if match is None or result.get("status") != "ok" or result["fold"] != args.fold:
        continue
    rows.append(dict(match.groupdict(), k=int(match["k"]), dataset=result["dataset"], task=result["task_type"],
                     test_error=result["test_error"], n_train=result["n_train"], runtime=result["runtime"]))
runs = pd.DataFrame(rows)
if not len(runs):
    raise SystemExit(f"no cross-fit run under {join(args.root, 'xfit', 'runs')}")
print(f"{len(runs)} runs over {runs['dataset'].nunique()} datasets; arms with a full context: "
      f"{sorted(runs[runs['ctx'] == 'both'].groupby(['k', 'ad', 't'], dropna=False).size().items())}")

board = common.scores(args.root)
board = board[(board["enc"] == "S") & (board["fold"] == args.fold)].set_index(["head", "k", "dataset"])["test_error"]
full = runs[runs["ctx"] == "both"]
half = runs[runs["ctx"] == "0"]


def arm(frame: pd.DataFrame, k: int, ad=None, t=None) -> pd.Series:
    """One arm's error per (head, dataset)."""
    rows_ = frame[frame["k"] == k]
    for column, value in (("ad", ad), ("t", t)):
        rows_ = rows_[rows_[column].isna() if value is None else rows_[column] == value]
    return rows_.set_index(["head", "dataset"])["test_error"].sort_index()


arms = {"frozen": arm(full, 0), "cross_fit": arm(full, 8, "oof", "0"),
        "pack_0": arm(full, 8, "0"), "pack_1": arm(full, 8, "1"),
        "half_seen": arm(half, 8, "0"), "half_unseen": arm(half, 8, "1")}
arms["one_pack"] = pd.concat([arms["pack_0"], arms["pack_1"]], axis=1).mean(axis=1)
for name, k in (("own_pack", 8), ("mix", 4), ("board_frozen", 0)):
    index = arms["frozen"].index
    arms[name] = pd.Series([board.get((head, k, dataset), np.nan) for head, dataset in index],
                           index=index, dtype=float).dropna()
# The K = 0 arm reads the frozen layers the board's own MMView0 reads, on the same rows: a check on the harness.
check = pd.concat([arms["frozen"].rename("a"), arms["board_frozen"].rename("b")], axis=1).dropna()
print(f"K = 0 against the board's MMView0 on {len(check)} runs: largest absolute difference "
      f"{float((check['a'] - check['b']).abs().max()):.2g}")

COMPARISONS = [("cross_fit", "pack_0"), ("cross_fit", "pack_1"), ("cross_fit", "one_pack"),
               ("cross_fit", "own_pack"), ("cross_fit", "mix"), ("cross_fit", "frozen"),
               ("cross_fit", "half_unseen"), ("one_pack", "own_pack"), ("mix", "own_pack"),
               ("half_seen", "half_unseen")]
tests = []
for head in sorted(arms["frozen"].index.get_level_values(0).unique()):
    for a, b in COMPARISONS:
        if a not in arms or b not in arms:
            continue
        first, second = (arms[a].loc[head], arms[b].loc[head])
        if not len(first) or not len(second):
            continue
        tests.append(dict(head=common.HEADS.get(head, head), comparison=f"{a} vs {b}", **common.paired(first, second)))
table = pd.DataFrame(tests)
with pd.option_context("display.width", 220, "display.float_format", "{:.4g}".format):
    print()
    print(table.to_string(index=False))

# Per dataset and head: every arm's error, and the two gaps the trade is made of.
wide = pd.concat({name: series for name, series in arms.items()}, axis=1)
wide.index.names = ["head", "dataset"]
wide = wide.reset_index()
wide["cross_fit_over_one_pack"] = wide["cross_fit"] / wide["one_pack"] - 1
wide["one_pack_over_own_pack"] = wide["one_pack"] / wide["own_pack"] - 1
wide["mix_over_own_pack"] = wide["mix"] / wide["own_pack"] - 1
if exists(args.shift):
    shift = pd.read_csv(args.shift)
    shift["seam"] = shift["cross_fitted"] - shift["one_pack"]
    shift["test_gap"] = shift["test_foreign"] - shift["test_matching"]
    wide = wide.merge(shift[["dataset", "seam", "test_gap", "cross_fitted", "moved_over_spread"]], on="dataset",
                      how="left")
    from scipy.stats import spearmanr
    print("\nthe seam against what cross-fitting costs, per head:")
    for head, frame in wide.groupby("head"):
        both = frame[["seam", "cross_fit_over_one_pack"]].dropna()
        rho, p = spearmanr(both["seam"], both["cross_fit_over_one_pack"])
        print(f"  {common.HEADS.get(head, head):14s} n={len(both)} rho={rho:+.2f} p={p:.3g}")
else:
    print(f"\nno {args.shift}: run bin/analysis/oof_shift.py for the seam")

order = ["frozen", "own_pack", "one_pack", "cross_fit", "mix"]
labels = {"frozen": "frozen\n(K = 0)", "own_pack": "the fold's\nown pack", "one_pack": "one half's\npack",
          "cross_fit": "cross-\nfitted", "mix": "the mix\n(K = 4)"}
heads = sorted(wide["head"].unique())
fig, axes = common.figure(1, len(heads) + 1, width=2.6, height=2.6)
for ax, head in zip(axes[0], heads):
    frame = wide[wide["head"] == head]
    median = [float((frame[name] / frame["frozen"] - 1).median() * 100) for name in order]
    colours = [common.MUTED if name in ("frozen", "own_pack") else
               common.PALETTE[1] if name == "cross_fit" else common.PALETTE[0] for name in order]
    ax.bar(range(len(order)), median, width=0.7, color=colours)
    ax.axhline(0, color=common.INK2, linewidth=0.8)
    ax.set_xticks(range(len(order)), [labels[name] for name in order], fontsize=7)
    ax.set_ylabel("median error against the frozen views, %")
    ax.set_title(common.HEADS.get(head, head), loc="left", color=common.INK)
    ax.grid(axis="x", visible=False)
ax = axes[0][-1]
if "seam" in wide:
    for head in heads:
        frame = wide[wide["head"] == head].dropna(subset=["seam"])
        ax.scatter(frame["seam"], frame["cross_fit_over_one_pack"] * 100, s=12, color=common.HEAD_COLOR[head],
                   edgecolor="white", linewidth=0.4, label=common.HEADS.get(head, head))
    ax.axhline(0, color=common.INK2, linewidth=0.8)
    ax.set(xlabel="the seam: AUC above the one-pack null", ylabel="cross-fitting against one pack, %")
    ax.legend(loc="upper left", fontsize=7)
    ax.set_title("Where the seam is wide, cross-fitting costs", loc="left", color=common.INK)
common.save(args.name, wide, fig)
