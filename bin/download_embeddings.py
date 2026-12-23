"""Fetch the shared MMView caches for K=0 through K=8."""
import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from mmview_codec import unpack
from multabench.datasets.all_datasets import MulTaBenchDatasetID
from multabench.embeddings.hub import parse_encoder
from multabench.embeddings.jobs import list_jobs

REPO = "mrsergazinov/multabench-mmview-embeddings"


def plan(datasets, sizes, folds):
    encoders = [parse_encoder(f"{family}-{size}-{kind}") for size in sizes
                for family in ("e5", "dino") for kind in ("layers", "mmview")]
    return list_jobs(encoders, datasets, folds=folds)


def restore(job, root, files, download):
    folder = root / job.path
    meta = folder / "meta.json"
    dest = folder / "embeddings.npz"
    expected = dict(dataset=job.dataset.name, encoder=job.encoder.value)
    if job.fold is not None:
        expected.update(fold=job.fold, size="10k", seeds=list(range(42, 50)))
    existing = meta.exists()
    source = meta if existing else download(job.path + "/meta.json")
    info = json.loads(source.read_text())
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f"{job.path}: expected {key}={value}")
    if existing and dest.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    packed = job.path + "/embeddings.mmz.zst"
    if packed in files:
        unpack(download(packed), dest)
    else:
        os.link(download(job.path + "/embeddings.npz"), dest)
    if not existing:
        os.link(source, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", choices=[d.name for d in MulTaBenchDatasetID])
    group.add_argument("--all", action="store_true", help="all 80 datasets")
    parser.add_argument("--size", choices=["small", "large", "both"], default="both")
    parser.add_argument("--fold", type=int, choices=range(6), help="default: all six folds")
    parser.add_argument("--dry-run", action="store_true", help="list cache directories offline")
    args = parser.parse_args()
    datasets = list(MulTaBenchDatasetID) if args.all else [MulTaBenchDatasetID[args.dataset]]
    sizes = ["small", "large"] if args.size == "both" else [args.size]
    jobs = plan(datasets, sizes, range(6) if args.fold is None else [args.fold])
    if args.dry_run:
        for job in jobs:
            print(job.path)
        return
    root = Path(os.environ["MULTABENCH_MMVIEW_CACHES"])
    repo = HfApi().dataset_info(REPO)
    files = {f.rfilename for f in repo.siblings}
    print(f"{REPO} at {repo.sha}")

    def download(name):
        return Path(hf_hub_download(REPO, name, repo_type="dataset", revision=repo.sha,
                                    local_dir=root / ".downloads"))

    for i, job in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {job.path}")
        restore(job, root, files, download)


if __name__ == "__main__":
    main()
