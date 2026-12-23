"""Put every dataset in the Hub cache before a sweep: python bin/prefetch.py [--jobs 4] [--datasets a,b]

A run that finds its dataset's image shards unextracted extracts them itself, and two runs of the same dataset at
once leave each other a half-written directory, so a sweep over shared GPUs prefetches first. One process per
dataset, so no two touch the same directory.
"""
import argparse
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multabench.benchmark.load import load_multabench_dataset  # noqa: E402
from multabench.datasets.all_datasets import MulTaBenchDatasetID  # noqa: E402


def fetch(name: str) -> str:
    try:
        dataset = load_multabench_dataset(MulTaBenchDatasetID[name])
        return f"{name}: {len(dataset.x)} rows, {dataset.x.shape[1]} columns"
    except Exception:  # noqa: BLE001 - one dataset's failure must not stop the rest
        return f"{name} FAILED {traceback.format_exc()[-300:]}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--datasets", default=None, help="names, comma-separated; default: all 80")
    args = parser.parse_args()
    names = args.datasets.split(",") if args.datasets else [d.name for d in MulTaBenchDatasetID]
    failed = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for line in pool.map(fetch, names):
            print(line, flush=True)
            if " FAILED " in line:
                failed.append(line.split()[0])
    if failed:
        raise SystemExit(f"Could not prefetch {', '.join(failed)}")
