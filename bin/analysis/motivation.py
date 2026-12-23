"""The motivation: across the board's own models, does fine-tuning the encoders (TAR) beat freezing them, and what
does it cost?

    source bin/env.sh; $PY bin/analysis/motivation.py

Upstream's runs only, no MMView: for each model that has both a frozen and a TAR entry at an encoder size, the
mean error per dataset of TAR against Frozen (wins, losses, median relative error), and what TAR adds to the cost
per 1,000 rows (its fine-tune, from upstream's measured embedding table).
"""
import argparse

import pandas as pd

import common
from multabench.leaderboard import export  # noqa: E402
from multabench.result_keys import ResultKey  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", default="motivation")
args = parser.parse_args()
runs = export.load_entries()
runs = runs[runs[ResultKey.STATUS] == "ok"]
cost = export.cost(runs)
cost = cost[(cost["tier"] == "all") & (cost["task"] == "all") & (cost["modality"] == "all")].set_index("entry")
rows = []
for size, frozen, tar in (("S", "Frozen-S", "TAR-S"), ("L", "Frozen-L", "TAR-L")):
    for model in sorted(runs[ResultKey.MODEL].unique()):
        pair = {kind: runs[runs[export.ENTRY] == f"{model} ({kind})"] for kind in (frozen, tar)}
        if not all(len(v) for v in pair.values()):
            continue
        errors = {kind: common.dataset_errors(v) for kind, v in pair.items()}
        test = common.paired(errors[tar], errors[frozen])
        if not test["n"]:
            continue
        entry = f"{model} ({tar})"
        rows.append(dict(model=model, enc=size, **test,
                         tar_finetune_s_per_1k=cost["finetune_s_per_1k"].get(entry, float("nan")),
                         tar_total_s_per_1k=cost.loc[entry, ["train_s_per_1k", "inference_s_per_1k",
                                                             "finetune_s_per_1k", "text_encode_s_per_1k",
                                                             "image_encode_s_per_1k"]].sum()
                         if entry in cost.index else float("nan")))
out = pd.DataFrame(rows)
wins = int((out["median_relative"] < 0).sum())
with pd.option_context("display.width", 220, "display.float_format", "{:.4g}".format):
    print(f"TAR against Frozen over {len(out)} model-size pairs: TAR has the lower median error on {wins}")
    print(out[["model", "enc", "wins", "losses", "median_relative", "p_sign", "tar_finetune_s_per_1k",
               "tar_total_s_per_1k"]].to_string(index=False))

fig, axes = common.figure(1, 2, width=3.4, height=3.2)
ax = axes[0][0]
ordered = out.sort_values("median_relative")
colours = [common.PALETTE[0] if g < 0 else common.PALETTE[1] for g in ordered["median_relative"]]
ax.barh(range(len(ordered)), ordered["median_relative"] * 100, color=colours, height=0.7)
ax.axvline(0, color=common.INK2, linewidth=0.8)
ax.set(yticks=range(len(ordered)), yticklabels=[f"{m} ({e})" for m, e in zip(ordered["model"], ordered["enc"])],
       xlabel="TAR's error against Frozen's, median over datasets, %")
ax.tick_params(axis="y", labelsize=6)
ax.set_title(f"Fine-tuning the encoders helps {wins} of {len(out)}", loc="left", color=common.INK)
ax.grid(axis="y", visible=False)
ax = axes[0][1]
ax.scatter(out["tar_finetune_s_per_1k"], out["median_relative"] * 100, s=14, color=common.PALETTE[0],
           edgecolor="white", linewidth=0.5)
ax.axhline(0, color=common.INK2, linewidth=0.8)
ax.set(xscale="log", xlabel="what TAR's fine-tune costs, GPU s per 1,000 rows",
       ylabel="TAR's error against Frozen's, %")
ax.set_title("What it costs", loc="left", color=common.INK)
common.save(args.name, out, fig)
