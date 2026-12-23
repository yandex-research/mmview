"""The cost-accuracy front: what each entry's accuracy costs in GPU time per 1,000 rows.

    source bin/env.sh; $PY bin/analysis/cost_front.py [--board exp/boards/data.csv]

An entry's cost is what one run of it needs per 1,000 rows: the head's fit and predict time (the run JSONs' medians,
which exclude reading the embeddings) plus what its embeddings cost - for the published entries from upstream's
measured table (multabench/leaderboard/embedding_cost.csv, through export.cost), and for MMView from its caches'
own meta.json: the layer cache's encode time, and, for K > 0, the whole 8-adapter pack's fine-tune time, charged to
every K > 0 (conservative: K = 4 reuses 4 of the 8). Accuracy is the Elo of the board asked for.

GPU seconds are not comparable across GPU types; each entry's GPU is kept in the output, and the A100-equivalent
column rescales them by NVIDIA's dense BF16 throughput, for reference only. The paper uses unscaled times.
"""
import argparse
import json
import os
from glob import glob
from os.path import join

import numpy as np
import pandas as pd

import common
from multabench.leaderboard import export  # noqa: E402
from multabench.result_keys import ResultKey  # noqa: E402

# NVIDIA's datasheets, dense BF16 = the sparse figure / 2, against the A100 SXM's 312 TFLOPS.
A100_EQUIVALENT = {"NVIDIA A100-SXM4-40GB": 1.0, "NVIDIA A100-SXM4-80GB": 1.0, "NVIDIA H100 PCIe": 2.42,
                   "NVIDIA H100 80GB HBM3": 3.17, "NVIDIA H200": 3.17, "NVIDIA B200": 7.21, "NVIDIA B300 SXM6 AC": 7.21}
CACHES = {"e5-small": "S", "dino-small": "S", "e5-large": "L", "dino-large": "L"}

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--root", default=common.ROOT)
parser.add_argument("--board", default=join(common.REPO, "exp", "boards", "data.csv"))
parser.add_argument("--which", default="all 80")
parser.add_argument("--name", default="cost_front")
args = parser.parse_args()


def cache_costs() -> pd.DataFrame:
    """Per encoder cache and dataset: seconds to encode 1,000 rows, and to fine-tune on 1,000 training rows."""
    rows = []
    for path in glob(join(os.environ["MULTABENCH_MMVIEW_CACHES"], "embeddings-*", "*", "**", "meta.json"),
                     recursive=True):
        with open(path) as f:
            meta = json.load(f)
        if "encode_seconds" not in meta:
            raise SystemExit(f"{path} lacks encoder timings. Use locally timed caches or exp/cost_front/data.csv.")
        encode = sum(meta["encode_seconds"].values()) / meta["n_rows"] * 1000
        finetune = meta.get("finetune_seconds", 0.0) / max(meta.get("n_train", 1), 1) * 1000
        rows.append(dict(cache=meta["encoder"], dataset=meta["dataset"], fold=meta.get("fold", -1),
                         encode_s_per_1k=encode, finetune_s_per_1k=finetune, gpu=meta.get("gpu_type")))
    if not rows:
        raise SystemExit("No timed caches found. See REPRODUCE.md for the saved cost table.")
    return pd.DataFrame(rows)


caches = cache_costs()
print(f"{len(caches)} cache meta files under {os.environ['MULTABENCH_MMVIEW_CACHES']}")
layers = caches[caches["cache"].str.endswith("-layers")].groupby("cache")["encode_s_per_1k"].mean()
packs = caches[caches["cache"].str.endswith("-mmview")].groupby("cache")[["finetune_s_per_1k", "encode_s_per_1k"]].mean()
ours = common.scores(args.root)
missing, rows = set(), []
for (head, k, enc), sub in ours.groupby(["head", "k", "enc"]):
    size = "small" if enc == "S" else "large"
    wanted = [f"{name}-{size}-layers" for name in ("e5", "dino")]
    wanted += [f"{name}-{size}-mmview" for name in ("e5", "dino")] if k else []
    missing |= {cache for cache in wanted if cache not in layers.index and cache not in packs.index}
    encode = sum(layers.get(f"{name}-{size}-layers", 0.0) for name in ("e5", "dino"))
    pack = sum(packs["finetune_s_per_1k"].get(f"{name}-{size}-mmview", 0.0) for name in ("e5", "dino")) if k else 0.0
    pack += sum(packs["encode_s_per_1k"].get(f"{name}-{size}-mmview", 0.0) for name in ("e5", "dino")) if k else 0.0
    rows.append(dict(entry=f"{common.HEADS[head]} (MMView{k}-{enc})", model=common.HEADS[head],
                     encoding=f"mmview{k}-{enc}", head=head, k=k, enc=enc,
                     train_s_per_1k=sub["train_time_per_1k_s"].median(),
                     inference_s_per_1k=sub["inference_time_per_1k_s"].median(),
                     encode_s_per_1k=encode, finetune_s_per_1k=pack, gpu=sub["gpu_type"].mode().iat[0]))
mine = pd.DataFrame(rows)
if missing:
    print(f"WARNING: no cache here for {sorted(missing)}, so those entries are charged nothing for their embeddings; "
          f"run this where every cache is")
published = export.cost(export.load_entries())
published = published[(published["tier"] == "all") & (published["task"] == "all") & (published["modality"] == "all")]
published = published.rename(columns={ResultKey.MODEL: "model"})
published["encode_s_per_1k"] = published["text_encode_s_per_1k"] + published["image_encode_s_per_1k"]
published = published[["entry", "model", "encoding", "train_s_per_1k", "inference_s_per_1k", "encode_s_per_1k",
                       "finetune_s_per_1k", "gpu"]]
cost = pd.concat([mine, published], ignore_index=True)
cost["total_s_per_1k"] = cost[["train_s_per_1k", "inference_s_per_1k", "encode_s_per_1k", "finetune_s_per_1k"]].sum(1)
cost["a100_s_per_1k"] = cost["total_s_per_1k"] * cost["gpu"].map(A100_EQUIVALENT).fillna(np.nan)

board = pd.read_csv(args.board)
board = board[board["board"] == args.which][["entry", "elo", "elo_low", "elo_high", "rank"]]
front = cost.merge(board, on="entry", how="inner").sort_values("total_s_per_1k")
best = front.sort_values("total_s_per_1k").assign(best=lambda f: f["elo"].cummax())
on_front = best[best["elo"] >= best["best"]]
with pd.option_context("display.width", 220, "display.float_format", "{:.3g}".format):
    print(f"the front of {args.which} ({len(front)} entries with both a cost and an Elo):")
    print(on_front[["entry", "total_s_per_1k", "a100_s_per_1k", "elo", "rank", "gpu"]].to_string(index=False))

fig, axes = common.figure(1, 1, width=5.0, height=3.6)
ax = axes[0][0]
others = front[~front["encoding"].astype(str).str.startswith("mmview")]
ax.scatter(others["total_s_per_1k"], others["elo"], s=14, color=common.MUTED, edgecolor="white", linewidth=0.4,
           label="published entries")
for head in sorted(front[front["encoding"].astype(str).str.startswith("mmview")]["head"].dropna().unique()):
    sub = front[front["head"] == head].sort_values("k")
    ax.plot(sub["total_s_per_1k"], sub["elo"], marker="o", markersize=5, color=common.HEAD_COLOR[head],
            label=f"{common.HEADS[head]} MMView")
    for _, row in sub.iterrows():
        ax.annotate(f"K={row['k']} {row['enc']}", (row["total_s_per_1k"], row["elo"]), xytext=(4, 3),
                    textcoords="offset points", fontsize=6, color=common.INK2)
ax.step(on_front["total_s_per_1k"], on_front["elo"], where="post", color=common.INK2, linewidth=1, linestyle="--",
        label="front")
ax.set(xscale="log", xlabel="GPU seconds per 1,000 rows (fit, predict, encode, fine-tune)",
       ylabel=f"Elo, {args.which}")
ax.set_title("Cost against accuracy", loc="left", color=common.INK)
ax.legend(loc="lower right")
common.save(args.name, front, fig)
