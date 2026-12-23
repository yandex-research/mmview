"""Cross-fitted adapters: does MMView gain from adapters that were tuned on the very rows its head reads as context?

    source bin/env.sh
    $PY bin/crossfit.py finetune --dataset_name D --half 0
    $PY bin/crossfit.py run --model mmview4iclv2 --dataset_name D --context 0 --adapters 1
    $PY bin/crossfit.py run --model mmview8kumo --dataset_name D --context both --adapters oof --test_source 0
    $PY bin/crossfit.py jobs finetune > finetunes.txt; $PY bin/crossfit.py jobs run --ks 1,2,3,4,5,6,7,8 > runs.txt
    $PY bin/crossfit.py jobs run --contexts both --ks 4,8 --ads 0,oof,all --test_sources 0,mean > oof.txt

halves splits a fold's training rows in two, by class for classification. finetune tunes MMView's 8 adapters on one
half, as the fold's own cache is tuned on all of them; the cache still embeds every row of the fold, so either half can
be a context. run fits the head on the context half only, with the adapters of that half (seen) or of the other
(unseen), and scores the fold's test rows; only where the adapters come from differs between the two. K = 0 reads no
adapters and is run once per context.

With --context both the head reads all of the fold's training rows, and --adapters chooses what embeds them:

    0, 1   one half's pack for every row, so half of the context is the rows that pack was tuned on
    all    the fold's own pack, tuned on all of the context, as the board's runs read it
    oof    the stacking-style cross-fitted encoder, assembled from the two packs: a row of half h reads the pack
           tuned on the other half, so no row is embedded by a pack that saw it, and the test rows read the pack
           --test_source (0, 1, or the mean of both). Nothing is fine-tuned again; the two packs already embed every
           row of the fold. The arm is honest about every context row and pays for it in a different coin: its
           context is a patchwork of two embedding spaces, and the test rows sit in one of them.

Under <root>/xfit: caches/h<half>/ and caches/oof-t<source>/ in the layout of MMView's caches (the frozen layer
caches linked in), and runs/<head>-k<K>-ctx<context>[-ad<adapters>][-t<source>]/<run name>.json with the run's
predictions as .npz next to it.
"""
import argparse
import json
import os
import shlex
import sys
import time
import traceback
from os.path import exists, join

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multabench.benchmark.runs import Run  # noqa: E402
from multabench.benchmark.splits import SEED, SPLITS, Size  # noqa: E402
from multabench.datasets.all_datasets import Modality, MulTaBenchDatasetID, dataset_modality  # noqa: E402
from multabench.encoders.constants import ImageEncoder, TextEncoder  # noqa: E402

TEXT, IMAGE = TextEncoder.E5_SMALL, ImageEncoder.DINO_SMALL
HEADS, SIZE = ("iclv2", "tabpfn3p5", "kumo"), Size.TEN_K
BOTH, OOF, ALL = "both", "oof", "all"  # --context both; --adapters oof, all
MEAN = "mean"  # --test_source mean


def halves(y: np.ndarray, is_cls: bool, fold: int):
    """The positions of the training rows of each half: every class split in two, an odd one's extra row at random."""
    rng, rows = np.random.default_rng(SEED + fold), np.arange(len(y))
    if is_cls:
        groups = [rng.permutation(rows[y == label]) for label in np.unique(y)]
        first = np.concatenate([group[:(len(group) + rng.integers(0, 2)) // 2] for group in groups])
    else:
        first = rng.permutation(rows)[:len(rows) // 2]
    return np.sort(first), np.setdiff1d(rows, first)


def context(y: np.ndarray, is_cls: bool, fold: int, which: str) -> np.ndarray:
    """The positions of the rows the head reads: one half, or all of the fold's training rows at --context both."""
    return np.arange(len(y)) if which == BOTH else halves(y, is_cls, fold)[int(which)]


def tuned_cache(dataset: MulTaBenchDatasetID) -> str:
    return f"{TEXT}-mmview" if dataset_modality(dataset) == Modality.TEXT else f"{IMAGE}-mmview"


def with_layers(path: str) -> str:
    """A cache directory with the frozen layer caches, which no fine-tune changes, linked in."""
    os.makedirs(path, exist_ok=True)
    for encoder in (TEXT, IMAGE):
        name = f"embeddings-{encoder}-layers"
        if not os.path.lexists(join(path, name)):
            try:
                os.symlink(os.path.abspath(join(os.environ["MULTABENCH_MMVIEW_CACHES"], name)), join(path, name))
            except FileExistsError:
                if not os.path.islink(join(path, name)):
                    raise
    return path


def cache_root(root: str, half: int) -> str:
    """The half's cache directory: its pack, tuned on the half's rows, and the frozen layers."""
    return with_layers(join(root, "xfit", "caches", f"h{half}"))


def oof_cache_root(root: str, dataset_id: MulTaBenchDatasetID, fold: int, test_source: str) -> str:
    """The cross-fitted cache, built once per dataset and fold from the two halves' packs and then read like any other:
    the inputs of a row of half h take their embedding from the pack tuned on the other half, and the inputs only the
    test rows carry take theirs from the pack test_source, or the mean of the two packs' (renormalized for text, whose
    embeddings are unit vectors). An input that two rows of different halves share has no honest pack and takes the
    mean as well; the counts go into the cache's meta. No encoder runs: both packs already embed every row of the fold,
    so this is the cross-fitting a reviewer would ask for, at the cost of the two fine-tunes already done."""
    from multabench.benchmark.load import load_multabench_dataset, split_dataset
    from multabench.embeddings.hub import META_JSON, embeds_text, parse_encoder, read_embeddings, write_embeddings
    from multabench.embeddings.jobs import EmbeddingJob
    path = with_layers(join(root, "xfit", "caches", f"oof-t{test_source}"))
    encoder = parse_encoder(tuned_cache(dataset_id))
    job = EmbeddingJob(encoder, dataset_id, SIZE, fold)
    out = join(path, job.path)
    if exists(join(out, META_JSON)):
        return path
    packs = [read_embeddings(join(root, "xfit", "caches", f"h{half}", job.path)) for half in (0, 1)]
    dataset = load_multabench_dataset(dataset_id)
    split = split_dataset(dataset, fold=fold, size=SIZE)
    keys = packs[0].inputs
    # The packs hold the same inputs, in any order, so the second one is read through its own row of each input.
    other = np.array(packs[1].rows(keys, feature="the other half's pack"))
    source = input_sources(dataset, split, fold, encoder, packs[0].meta["features"], keys, test_source)
    merged = np.empty_like(packs[0].embeddings)
    take = [np.flatnonzero(source == s) for s in (0, 1)]
    merged[take[0]] = packs[0].embeddings[take[0]]
    merged[take[1]] = packs[1].embeddings[other[take[1]]]
    shared = np.flatnonzero(source == 2)
    if len(shared):
        mean = (packs[0].embeddings[shared] + packs[1].embeddings[other[shared]]) / 2
        if embeds_text(encoder):  # the text packs' embeddings are unit vectors, and the mean of two is not
            mean /= np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-12)
        merged[shared] = mean
    counts = {name: int((source == s).sum()) for s, name in enumerate(("pack 0", "pack 1", "the mean of both"))}
    print(f"Cross-fitted cache over {len(keys)} inputs, embedded by {counts}")
    meta = dict(packs[0].meta, crossfit=dict(inputs=counts, test_source=test_source, fold=fold))
    staging = out + f".tmp{os.getpid()}"  # a complete directory, then one rename, for the runner's parallel workers
    write_embeddings(staging, inputs=list(keys), embeddings=merged, meta=meta, dtype=packs[0].embeddings.dtype)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        os.rename(staging, out)
    except OSError as error:  # another worker got there first; its directory is the same cache
        if not exists(join(out, META_JSON)):
            raise
        print(f"Keeping the cache another worker wrote: {error}")
        for name in os.listdir(staging):
            os.unlink(join(staging, name))
        os.rmdir(staging)
    return path


def input_sources(dataset, split, fold: int, encoder, features, keys, test_source: str) -> np.ndarray:
    """Which pack embeds each of the cache's inputs under cross-fitting: 0, 1, or 2 for the mean of both. A row of
    half h reads the pack of the other half, which never saw it. An input that only the test rows carry reads
    test_source, as a deployed cross-fitted encoder must pick one. An input two rows of different halves share has no
    pack that saw neither, so it reads the mean; the smallest datasets have a few, repeated short strings."""
    from multabench.embeddings.hub import encoder_inputs, input_values
    first = halves(split.y_train.to_numpy(), dataset.is_cls, fold)[0]
    in_first = np.zeros(len(split.y_train), dtype=bool)
    in_first[first] = True
    carried = {}  # input -> the halves whose rows carry it
    for col in features:
        for key, is_first in zip(encoder_inputs(encoder, col, input_values(split.x_train, encoder, col)), in_first):
            carried.setdefault(key, set()).add(0 if is_first else 1)
    default = 2 if test_source == MEAN else int(test_source)
    pack = {(0,): 1, (1,): 0, (0, 1): 2}
    return np.array([pack[tuple(sorted(carried[key]))] if key in carried else default for key in keys])


def widen_validation():
    """The fine-tune holds out a tenth of its rows and stratifies that on 20 quantiles of the target, which needs at
    least as many held-out rows as the target has distinct bins. A half of the benchmark's smallest fold (266 training
    rows) has 13, and fewer bins than that would be a different recipe, so here the held-out share grows to one row per
    bin instead. Only this script patches it, both halves of a dataset alike, so that a dataset is not dropped from the
    cross-fit for its size; no board run goes through this path."""
    from multabench.finetune.train_args import REGRESSION_BINS
    from multabench.interfaces import mmview
    from multabench.preprocessing.discretize import discretize_numerical
    from multabench.preprocessing.splits import VAL_RATIO, split_to_val
    original = mmview.finetuning_split

    def split(x, y, is_cls):
        binned = y if is_cls else discretize_numerical(y, n_bins=REGRESSION_BINS)
        strata = binned.nunique()
        if int(len(binned) * VAL_RATIO) >= strata:
            return original(x=x, y=y, is_cls=is_cls)
        ratio = (strata + 1) / len(binned)  # int() truncates the share back to a count, so ask for one row over
        print(f"Validation share {ratio:.3f}, not {VAL_RATIO}: {len(binned)} rows over {strata} strata")
        return split_to_val(x=x, y=binned, is_cls=True, val_ratio=ratio)

    mmview.finetuning_split = split


def finetune(args):
    from multabench.benchmark.load import load_multabench_dataset, split_dataset
    from multabench.embeddings.compute import compute_embeddings
    from multabench.embeddings.hub import META_JSON, parse_encoder
    from multabench.embeddings.jobs import EmbeddingJob
    from multabench.utils.devices import get_device
    widen_validation()
    dataset_id = MulTaBenchDatasetID[args.dataset_name]
    encoder = parse_encoder(tuned_cache(dataset_id))
    path = join(cache_root(args.root, args.half), EmbeddingJob(encoder, dataset_id, SIZE, args.fold).path)
    if exists(join(path, META_JSON)):
        print(f"Skipping: {path} exists")
        return
    dataset = load_multabench_dataset(dataset_id)
    y_train = split_dataset(dataset, fold=args.fold, size=SIZE).y_train.to_numpy()
    rows = halves(y_train, dataset.is_cls, args.fold)[args.half]
    print(f"Half {args.half}: {len(rows)} of the fold's {len(y_train)} training rows")
    compute_embeddings(dataset, encoder=encoder, path=path, device=get_device(device=args.device), size=SIZE,
                       fold=args.fold, train_rows=rows)


def arm(model: str, ctx: str, adapters: str, test_source: str = "0") -> str:
    """mmview4iclv2, 0, 1 -> iclv2-k4-ctx0-ad1, and mmview8kumo, both, oof, mean -> kumo-k8-ctxboth-adoof-tmean;
    K = 0 reads no adapters, and only cross-fitting has a test source to choose."""
    k, head = int(model[len("mmview")]), model[len("mmview") + 1:]
    name = f"{head}-k{k}-ctx{ctx}"
    return name if not k else name + f"-ad{adapters}" + (f"-t{test_source}" if adapters == OOF else "")


def encoders(dataset: MulTaBenchDatasetID):
    modality = dataset_modality(dataset)
    return TEXT if modality.has_text else None, IMAGE if modality.has_images else None


def run(args):
    dataset_id = MulTaBenchDatasetID[args.dataset_name]
    text, image = encoders(dataset_id)
    out = join(args.root, "xfit", "runs", arm(args.model, args.context, args.adapters, args.test_source))
    result = join(out, Run(args.model, dataset_id.name, text, image, SIZE, args.fold).name + ".json")
    if exists(result) and json.load(open(result)).get("status") == "ok" and not args.overwrite:
        print(f"Skipping: {result} exists")
        return
    from multabench.interfaces import mmview
    os.environ["MULTABENCH_MMVIEW_PREDICTIONS"] = out
    from benchmark import SHORT2MODELS
    from multabench.benchmark.load import load_multabench_dataset, split_dataset
    from multabench.utils.devices import get_device
    from multabench.utils.hardware import get_hardware_dict
    from multabench.utils.logging import get_current_commit_hash
    if error := SHORT2MODELS[args.model].env_error():
        raise RuntimeError(error)
    summary = dict(model=SHORT2MODELS[args.model].MODEL_NAME, dataset=dataset_id.name, fold=args.fold, size=str(SIZE),
                   task_type=dataset_id.name[:3], context=args.context, adapters=args.adapters,
                   test_source=args.test_source if args.adapters == OOF else None,
                   git=get_current_commit_hash(), timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        device = get_device(device=args.device)
        dataset = load_multabench_dataset(dataset_id)
        split = split_dataset(dataset, fold=args.fold, size=SIZE)
        rows = context(split.y_train.to_numpy(), dataset.is_cls, args.fold, args.context)
        if args.adapters == ALL:  # the fold's own pack, tuned on all of the training rows, as the board reads it
            os.environ[mmview.CACHE_DIR_ENV] = os.environ["MULTABENCH_MMVIEW_CACHES"]
        elif args.adapters == OOF:
            os.environ[mmview.CACHE_DIR_ENV] = oof_cache_root(args.root, dataset_id, args.fold, args.test_source)
        else:
            os.environ[mmview.CACHE_DIR_ENV] = cache_root(args.root, int(args.adapters))
        model = SHORT2MODELS[args.model](
            problem_type=dataset.task_type, device=device, dataset=dataset_id, image_folder=dataset.image_folder,
            image_column=dataset.image_column, text_encoder=text, image_encoder=image, fold=args.fold, size=SIZE)
        started = time.time()
        model.fit(split.x_train.iloc[rows], split.y_train.iloc[rows])
        metrics = model.score_all_metrics(X=split.x_test, y=split.y_test)
        model.save_predictions()
        summary.update(metrics, status="ok", runtime=time.time() - started, n_train=len(rows),
                       n_train_fold=len(split.y_train), n_test=len(split.y_test), **get_hardware_dict(device))
    except Exception as error:  # noqa: BLE001 - recorded, as benchmark.py records a failed run
        traceback.print_exc()
        summary.update(status="error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    os.makedirs(out, exist_ok=True)
    with open(result, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Summary written to {result}: {summary}")
    sys.exit(0 if summary["status"] == "ok" else 1)


def jobs(args):
    """Job lines for bin/runner.py: the fine-tunes still to do, or the runs whose caches exist and results don't."""
    from multabench.embeddings.hub import META_JSON, parse_encoder
    from multabench.embeddings.jobs import EmbeddingJob
    names = args.datasets.split(",") if args.datasets else [d.name for d in MulTaBenchDatasetID]
    python = '"$PY" bin/crossfit.py'
    root = shlex.quote(os.path.abspath(args.root))
    for dataset in (MulTaBenchDatasetID[name] for name in names):
        job = EmbeddingJob(parse_encoder(tuned_cache(dataset)), dataset, SIZE, args.fold)
        tuned = [exists(join(args.root, "xfit", "caches", f"h{half}", job.path, META_JSON)) for half in (0, 1)]
        if args.stage == "finetune":
            for half in (0, 1):
                if not tuned[half]:
                    print(f"{python} finetune --root {root} --dataset_name {dataset.name} --fold {args.fold} --half {half}")
            continue
        ks = [k for k in map(int, args.ks.split(",")) if k]  # K = 0 reads no adapters, so it is one run, not two
        for ctx in args.contexts.split(","):
            for head in HEADS:
                plan = [(0, "0", "0")]  # K = 0, whose arm name has neither adapters nor a test source
                for k in ks:
                    for adapters in args.ads.split(","):
                        sources = args.test_sources.split(",") if adapters == OOF else ("0",)
                        plan += [(k, adapters, source) for source in sources]
                for k, adapters, source in plan:
                    model = f"mmview{k}{head}"
                    result = join(args.root, "xfit", "runs", arm(model, ctx, adapters, source),
                                  Run(model, dataset.name, *encoders(dataset), SIZE, args.fold).name + ".json")
                    done = exists(result) and json.load(open(result)).get("status") == "ok"
                    if k == 0 or adapters == ALL:  # no half's pack is read, so nothing has to be tuned first
                        ready = True
                    else:
                        ready = all(tuned) if adapters == OOF else tuned[int(adapters)]
                    if not done and ready:
                        print(f"{python} run --root {root} --model {model} --dataset_name {dataset.name} --fold {args.fold} "
                              f"--context {ctx} --adapters {adapters}"
                              + (f" --test_source {source}" if adapters == OOF else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["finetune", "run", "jobs"])
    parser.add_argument("stage", nargs="?", choices=["finetune", "run"], help="jobs: which lines")
    parser.add_argument("--dataset_name", choices=[d.name for d in MulTaBenchDatasetID])
    parser.add_argument("--fold", type=int, default=0, choices=range(SPLITS))
    parser.add_argument("--half", type=int, choices=[0, 1], help="finetune: the half the adapters are tuned on")
    parser.add_argument("--model", help="run: mmview<K><head>, e.g. mmview4iclv2")
    parser.add_argument("--context", choices=["0", "1", BOTH], default="0",
                        help="run: the half the head reads, or both of them")
    parser.add_argument("--adapters", choices=["0", "1", OOF, ALL], default="0",
                        help="run: the half the adapters saw, the cross-fitted pair, or the fold's own pack")
    parser.add_argument("--test_source", choices=["0", "1", MEAN], default="0",
                        help="run, --adapters oof: the pack that embeds the inputs only the test rows carry")
    parser.add_argument("--contexts", default="0", help="jobs: the contexts, comma-separated, of 0, 1 and both")
    parser.add_argument("--ks", default="4,8", help="jobs: the K with adapters, comma-separated; K = 0 is always run")
    parser.add_argument("--ads", default="0,1", help="jobs: the --adapters values, comma-separated")
    parser.add_argument("--test_sources", default="0", help="jobs: the --test_source values, comma-separated")
    parser.add_argument("--datasets", default=None, help="jobs: names, comma-separated; default: all 80")
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--root", default=os.environ.get("MMVIEW_ROOT"))
    args = parser.parse_args()
    if not args.root:
        parser.error("Set MMVIEW_ROOT with source bin/env.sh or pass --root")
    if args.command == "jobs":
        if not args.stage:
            parser.error("jobs needs a stage (finetune or run)")
        for option, allowed in [("contexts", {"0", "1", BOTH}), ("ks", set(map(str, range(9)))),
                                ("ads", {"0", "1", OOF, ALL}), ("test_sources", {"0", "1", MEAN})]:
            if not set(getattr(args, option).split(",")) <= allowed:
                parser.error(f"--{option} expects a comma-separated subset of {sorted(allowed)}")
    elif not args.dataset_name:
        parser.error("--dataset_name is required for a single job")
    elif args.command == "finetune" and args.half is None:
        parser.error("finetune requires --half")
    elif args.command == "run" and not args.model:
        parser.error("run requires --model")
    {"finetune": finetune, "run": run, "jobs": jobs}[args.command](args)
