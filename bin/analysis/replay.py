"""Do the new runs reproduce the board, and do saved views recombine into real runs?

    source bin/env.sh; $PY bin/analysis/replay.py [--root $MMVIEW_ROOT]

Per run: its error against the board's run of the same system, dataset and fold (Kumo-Tabular and TabPFN-3.5 at
K = 0, 4, 8); its saved predictions rescored; its views pooled by combine against its own predictions; and each view
against the same slot reading the same embeddings in the other K runs of its head, dataset and fold. The last two are
what lets views saved by different runs stand for a run nobody made.
"""
import argparse

import numpy as np
import pandas as pd

import common

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--name", default="replay", help="exp/<name>/data.csv")
args = parser.parse_args()
runs = common.runs(args.root)
if runs.empty or not runs["status"].eq("ok").any():
    raise SystemExit(f"No successful runs found under {args.root}/runs")
ok = runs[runs["status"] == "ok"].copy()
print(f"{len(runs)} runs, {len(ok)} ok, {int((runs['status'] != 'ok').sum())} failed")
ok = ok.merge(common.board()[common.KEY + ["test_error"]].rename(columns={"test_error": "board_error"}),
              on=common.KEY, how="left")
seen, rows = {}, []
for _, run in ok.iterrows():
    row = {key: run[key] for key in common.KEY}
    row.update(test_error=run["test_error"], board_error=run["board_error"],
               board_diff=run["test_error"] - run["board_error"])
    try:
        saved = common.predictions(run)
    except FileNotFoundError:
        rows.append(dict(row, npz=False))
        continue
    row.update(npz=True, rescored_diff=common.error(run["task_type"], saved["y_true"], saved["y_pred"]) - run["test_error"])
    if "views" in saved:
        pooled = common.combine(saved["views"], saved["weights"], bool(saved["geometric"]))
        scale = max(1.0, float(np.abs(saved["y_pred"]).max()))
        row.update(pooled_diff=float(np.abs(pooled - saved["y_pred"]).max()) / scale, repeated=0, repeated_diff=0.0)
        for view in range(common.N_VIEWS):
            key = (run["head"], run["enc"], run["dataset"], run["fold"], view, common.source(run["dataset"], run["k"], view))
            if key in seen:
                row["repeated"] += 1
                row["repeated_diff"] = max(row["repeated_diff"], float(np.abs(saved["views"][view] - seen[key]).max()) / scale)
            else:
                seen[key] = saved["views"][view]
    rows.append(row)
out = pd.DataFrame(rows)
common.save(args.name, out)
print(f"runs without predictions: {int((~out['npz']).sum())}")
with pd.option_context("display.width", 200, "display.float_format", "{:.2e}".format):
    on_board = out.dropna(subset=["board_error"])
    if len(on_board):
        print("\nagainst the board, |error difference| relative to the board's error:")
        relative = (on_board["board_diff"].abs() / on_board["board_error"]).rename("relative")
        print(pd.concat([on_board, relative], axis=1).groupby(["head", "k", "enc"])["relative"].agg(["count", "median", "max"]))
    if "rescored_diff" not in out:
        raise SystemExit("No prediction archives found. Rerun the grid with bin/make_jobs.py.")
    print("\nsaved predictions rescored, |error difference|: max", out["rescored_diff"].abs().max())
    if "pooled_diff" in out:
        views = out.dropna(subset=["pooled_diff"])
        print("views pooled against the run's predictions, largest difference relative to the predictions' scale:")
        print(views.groupby("head")["pooled_diff"].agg(["count", "max"]))
        print("a view against the same slot and embeddings in another run:")
        print(views.groupby("head").agg(views=("repeated", "sum"), largest=("repeated_diff", "max")))
