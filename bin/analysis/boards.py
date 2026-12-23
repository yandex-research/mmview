"""MMView's entries on the leaderboard's boards: Elo, rank and win rate beside every published system.

    source bin/env.sh; $PY bin/analysis/boards.py [--ks 0,4,8] [--bootstraps 1000] [--jobs 4]

Our runs are added to the board's own with upstream's leaderboard code (multabench.leaderboard.export), each as its
own entry, e.g. "TabICLv2 (MMView4-S)", and every board is recomputed from scratch, so the published entries' numbers
are upstream's. Five boards: all datasets, the core 40, the further 40, the image datasets and the text ones; Elo is
anchored on RandomForest (Frozen-S) at 1000, bootstrapping over datasets.
"""
import argparse

import pandas as pd

import common
from multabench.leaderboard import export  # noqa: E402
from multabench.result_keys import ResultKey  # noqa: E402

BOARDS = {"all|all|all": "all 80", "core|all|all": "core 40", "extended|all|all": "further 40",
          "all|all|image": "image", "all|all|text": "text"}

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--ks", default="0,4,8")
parser.add_argument("--bootstraps", type=int, default=1000)
parser.add_argument("--jobs", type=int, default=4)
parser.add_argument("--name", default="boards")
args = parser.parse_args()
ours = common.scores(args.root)
ours = ours[ours["k"].isin([int(k) for k in args.ks.split(",")])].copy()
ours[ResultKey.MODEL] = ours["head"].map(common.HEADS)
ours[export.ENCODING] = "mmview" + ours["k"].astype(str) + "-" + ours["enc"]
ours[export.ENTRY] = ours[ResultKey.MODEL] + " (MMView" + ours["k"].astype(str) + "-" + ours["enc"] + ")"
ours[ResultKey.STATUS] = "ok"
runs = pd.concat([export.load_entries(), ours], ignore_index=True)
filters = [(keys, sub) for keys, sub in export._filters(runs) if "|".join(keys.values()) in BOARDS]
board = export._in_parallel(export._entry_board, filters, args.bootstraps, args.jobs)
board["board"] = (board["tier"] + "|" + board["task"] + "|" + board["modality"]).map(BOARDS)
board["rank"] = board.groupby("board")["elo"].rank(ascending=False).astype(int)
mine = board[board[export.ENCODING].astype(str).str.startswith("mmview")]
with pd.option_context("display.width", 220, "display.float_format", "{:.0f}".format):
    for name in BOARDS.values():
        sub = board[board["board"] == name]
        print(f"\n=== {name}: {len(sub)} entries, {int(sub['datasets'].max())} datasets")
        print(sub.head(8)[[export.ENTRY, "elo", "elo_low", "elo_high", "rank"]].to_string(index=False))
        rows = mine[mine["board"] == name].sort_values("rank")
        print("ours:")
        print(rows[[export.ENTRY, "elo", "elo_low", "elo_high", "rank"]].to_string(index=False))

heads = sorted(mine[ResultKey.MODEL].unique())
fig, axes = common.figure(1, len(heads), width=3.4, height=3.0, sharex=True)
best = board[board["board"] == "all 80"].sort_values("elo", ascending=False)
for ax, head in zip(axes[0], heads):
    rows = best[best[ResultKey.MODEL] == head].sort_values("elo")
    colours = [common.PALETTE[0] if str(e).startswith("mmview") else common.MUTED for e in rows[export.ENCODING]]
    y = range(len(rows))
    ax.barh(y, rows["elo"], xerr=[rows["elo"] - rows["elo_low"], rows["elo_high"] - rows["elo"]],
            color=colours, height=0.7, error_kw=dict(ecolor=common.INK2, elinewidth=0.8, capsize=2))
    ax.set(yticks=list(y), yticklabels=[str(e).replace(f"{head} (", "").rstrip(")") for e in rows[export.ENTRY]],
           xlabel="Elo, all 80 datasets", xlim=(max(900, rows["elo_low"].min() - 40), rows["elo_high"].max() + 40))
    ax.set_title(f"{head}: every encoding", loc="left", color=common.INK)
    ax.grid(axis="y", visible=False)
common.save(args.name, board, fig)
