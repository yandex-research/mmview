# Reproducing the experiments

## Scope

The main grid spans 80 datasets and six folds per dataset. Each run uses at most
10,000 training and 5,000 test rows.

| Encoders | Heads | K | Runs |
| --- | --- | --- | ---: |
| Small | TabICLv2, TabPFN-3.5, Kumo-Tabular | 0 through 8 | 12,960 |
| Large | TabICLv2, TabPFN-3.5 | 0, 4, 8 | 2,880 |

[Replay](exp/replay/data.csv) has one row per grid run. The npz flag records archive
availability during analysis. [Original submission scores](exp/board/mmview_runs.csv)
include 5,760 runs. Analyses use the new runs first and fill missing systems from
the submission, including the 1,440 large Kumo runs. Do not sum the two CSV counts.

The repository contains scores and analysis outputs. Regenerating per-view analyses
requires fresh prediction archives. Use the [released embeddings](https://huggingface.co/datasets/mrsergazinov/multabench-mmview-embeddings)
or compute them locally. The Git repository excludes raw datasets, weights,
adapters and prediction arrays. Timings use recorded GPU seconds per
1,000 rows across different hardware. The paper does not use the optional
`a100_s_per_1k` estimate. Each K above zero incurs the full eight-adapter pack cost.

## Experiment environment

Use Linux x86-64, Python 3.11, Git, tar, the `zstd` CLI and a CUDA GPU. Start in a fresh shell in
the repository root. The full environment uses MulTaBench's pinned dependencies.

```bash
uv venv --python 3.11 .venv-gpu
source .venv-gpu/bin/activate
uv pip install --no-deps -r requirements.txt
python bin/prepare.py
source bin/env.sh
python -m pytest -q tests
```

Preparation fetches the pinned public MulTaBench revision into a temporary directory,
extracts the package and leaderboard inputs into `.runtime/`, then links the changed
modules to `bin/multabench/`. To use an existing Git clone containing that commit,
run `python bin/prepare.py --source /path/to/MulTaBench` instead. Neither path edits
the source clone. Source `bin/env.sh` again in each new shell after activation.

Set `MMVIEW_ROOT` to an absolute scratch directory before sourcing to override
`.local/`. Set `MULTABENCH_MMVIEW_CACHES` to reuse an existing compatible cache.
Use your own authorized access to Hub datasets and checkpoints (`HF_TOKEN` where
required). TabPFN runs require `TABPFN_TOKEN`. Keep credentials outside Git.

## Try one fold

```bash
D=REG_TEXT_FIFA22_WAGES
python bin/download_embeddings.py --dataset "$D" --size small --fold 0
python bin/make_jobs.py --datasets "$D" --folds 0 --size S --heads iclv2 --ks 4 > "$MMVIEW_ROOT/one.txt"
python bin/runner.py "$MMVIEW_ROOT/one.txt" 0 --logs "$MMVIEW_ROOT/logs/one"
```

Inspect the JSON and prediction archive in `$MMVIEW_ROOT/runs/iclv2-k4-S/`.
The paper run for this fold had RMSE 9,108.895. Small numerical differences
are possible across devices. Run `python bin/analysis/replay.py` to rescore
the predictions and verify that the eight views reproduce the ensemble.
The runner executes shell commands from a trusted job file. Its second argument
lists GPU indices, one worker per index. Regenerate job files to skip successful
runs with saved predictions and retry failed or incomplete runs.

### Download options

Use `--dry-run` to print the expected directories offline. Omit `--fold` for all
six folds. Choose `--size small`, `--size large` or `--size both` (default).
The release stores frozen layers once per dataset and size, plus eight tuned views
per fold. Always use the matching fold to prevent test leakage. A single set of
caches supports all nine values of K, including configurations beyond the paper grid.

The downloader reads the Hub revision once per invocation. It validates metadata,
restores losslessly compressed FP32 arrays with member checksums and accepts original
NPZ files. It reuses existing complete caches. Allow disk space for both the
downloads in `$MULTABENCH_MMVIEW_CACHES/.downloads` and restored files. Lookup
keys include source text and image filenames. Follow the source dataset terms.
The benchmark still needs dataset rows, splits, labels and head weights.

## Main grid

The following commands run the full experiment. Each stage depends on the preceding
one. Choose the visible GPU indices for your machine.

```bash
run_jobs() {
  python bin/runner.py "$MMVIEW_ROOT/$1.txt" 0 --logs "$MMVIEW_ROOT/logs/$1"
}
python bin/prefetch.py --jobs 4
python bin/download_embeddings.py --all
```

Alternatively, to measure encoder costs or rebuild the embeddings from scratch,
use a separate empty cache directory and run the following in place of the download.

```bash
for size in small large; do
  python -m multabench.embeddings.embed_sweep \
    --encoders "e5-$size-layers,dino-$size-layers,e5-$size-mmview,dino-$size-mmview" \
    --output_dir "$MULTABENCH_MMVIEW_CACHES" --jobs_file "$MMVIEW_ROOT/$size.txt"
  run_jobs "$size"
done
```

With either source of embeddings, run the heads in the same shell.

```bash
python bin/make_jobs.py --size S --ks 0,1,2,3,4,5,6,7,8 > "$MMVIEW_ROOT/grid-S.txt"
python bin/make_jobs.py --size L --heads iclv2,tabpfn3p5 --ks 0,4,8 > "$MMVIEW_ROOT/grid-L.txt"
run_jobs grid-S
run_jobs grid-L
```

## Memorization ablation

The release covers standard folds. Cross-fitting requires new half-fold adapters.
Use fold 0 and small encoders. Train two packs per dataset. First hold the head's
context fixed at half 0 and change which half the adapters saw. Then use all training
rows and compare a single pack with out-of-fold embeddings. In the latter arm, test
rows use pack 0. Generate head jobs **after** both packs exist.

```bash
python bin/crossfit.py jobs finetune > "$MMVIEW_ROOT/halves.txt"
run_jobs halves
python bin/crossfit.py jobs run --contexts 0 --ks 4,8 --ads 0,1 > "$MMVIEW_ROOT/half.txt"
run_jobs half
python bin/crossfit.py jobs run --contexts both --ks 8 --ads 0,1,oof > "$MMVIEW_ROOT/full.txt"
run_jobs full
```

## Recompute analyses

Run after the grid and cross-fitting. The commands keep the reference CSVs in
`exp/` intact. The board calculation uses the pinned upstream baseline scores.

```bash
export MMVIEW_OUTPUT="$MMVIEW_ROOT/analysis"
(
set -e
for name in replay mix baselines boards probe rows k_curve crossfit_effect oof_shift; do
  python "bin/analysis/$name.py"
done
# Downloaded caches omit encoder timing metadata. Reuse the paper timings.
mkdir -p "$MMVIEW_OUTPUT/cost_front"
cp exp/cost_front/data.csv "$MMVIEW_OUTPUT/cost_front/data.csv"
# For locally timed caches, replace the two lines above with this command.
# python bin/analysis/cost_front.py --board "$MMVIEW_OUTPUT/boards/data.csv"
python bin/analysis/gain_vs_overfit.py --probe "$MMVIEW_OUTPUT/probe/data.csv"
python bin/analysis/oof_effect.py --shift "$MMVIEW_OUTPUT/oof_shift/data.csv"
python bin/make_figures.py --results "$MMVIEW_OUTPUT" --out "$MMVIEW_ROOT/figures"
)
```

Additional diagnostics in `bin/analysis/` cover bagging, error decomposition and
motivation. Their saved results have matching folder names in `exp/`.
