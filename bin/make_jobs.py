"""Job lines for MMView's head runs, one benchmark.py run per line, for bin/runner.py:

    source bin/env.sh; $PY bin/make_jobs.py --size S --heads iclv2 --ks 0,4,8 --have-caches > $MMVIEW_ROOT/jobs.txt

A run writes <root>/runs/<head>-k<K>-<size>/<run name>.json and, next to it, its predictions as <run name>.npz. Runs
with a finished result are left out. --have-caches keeps the folds whose adapter cache this host holds; --shard i/n
keeps every n-th fold, for hosts that share a disk.
"""
import argparse
import json
import shlex
import os
import sys
from os.path import exists, join

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multabench.benchmark.runs import Run  # noqa: E402
from multabench.benchmark.splits import SPLITS, Size  # noqa: E402
from multabench.datasets.all_datasets import Modality, MulTaBenchDatasetID, dataset_modality  # noqa: E402

SIZES = {"S": ("e5-small", "dino-small"), "L": ("e5-large", "dino-large")}

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--size", choices=list(SIZES), required=True)
parser.add_argument("--heads", default="iclv2,tabpfn3p5,kumo")
parser.add_argument("--ks", default="0,4,8")
parser.add_argument("--datasets", default=None, help="names, comma-separated; default: all 80")
parser.add_argument("--folds", default=",".join(map(str, range(SPLITS))))
parser.add_argument("--have-caches", action="store_true")
parser.add_argument("--shard", default="0/1")
parser.add_argument("--root", default=os.environ.get("MMVIEW_ROOT"))
args = parser.parse_args()
if not args.root:
    parser.error("Set MMVIEW_ROOT with source bin/env.sh or pass --root")
if not set(args.heads.split(",")) <= {"iclv2", "kumo", "tabpfn3p5"}:
    parser.error("Unknown head. Choose from iclv2, kumo, tabpfn3p5")
if not set(args.ks.split(",")) <= set(map(str, range(9))):
    parser.error("K must be between 0 and 8")
if not set(args.folds.split(",")) <= set(map(str, range(SPLITS))):
    parser.error(f"Folds must be between 0 and {SPLITS - 1}")
caches, (text, image) = os.environ["MULTABENCH_MMVIEW_CACHES"], SIZES[args.size]
datasets = [MulTaBenchDatasetID[d] for d in args.datasets.split(",")] if args.datasets else list(MulTaBenchDatasetID)
shard, shards = map(int, args.shard.split("/"))
if not 0 <= shard < shards:
    parser.error("Use --shard i/n with 0 <= i < n")
cells = [(d, int(f)) for d in datasets for f in args.folds.split(",")]
for dataset, fold in [cell for i, cell in enumerate(cells) if i % shards == shard]:
    modality = dataset_modality(dataset)
    tuned = f"{text}-mmview" if modality == Modality.TEXT else f"{image}-mmview"
    if args.have_caches and not exists(join(caches, f"embeddings-{tuned}", dataset.value, "10k", f"fold_{fold}",
                                            "meta.json")):
        continue
    encoders = (text if modality.has_text else None, image if modality.has_images else None)
    flags = "".join(f" --{kind}_encoder {name}" for kind, name in zip(("text", "image"), encoders) if name)
    for head in args.heads.split(","):
        for k in args.ks.split(","):
            out = join(args.root, "runs", f"{head}-k{k}-{args.size}")
            result = join(out, Run(f"mmview{k}{head}", dataset.name, *encoders, Size.TEN_K, fold).name + ".json")
            retry = ""
            if exists(result):
                with open(result) as f:
                    if json.load(f).get("status") == "ok" and exists(result[:-5] + ".npz"):
                        continue
                retry = " --overwrite"
            print(f"MULTABENCH_MMVIEW_PREDICTIONS={shlex.quote(out)} \"$PY\" bin/benchmark.py --model mmview{k}{head} --dataset_name "
                  f"{dataset.name} --fold {fold}{flags} --output_dir {shlex.quote(out)}{retry}")
