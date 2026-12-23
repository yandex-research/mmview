# Source from the repository root in an activated Python environment.
export PY="${PY:-python}"
export MMVIEW_ROOT="${MMVIEW_ROOT:-$PWD/.local}"
export MULTABENCH_MMVIEW_CACHES="${MULTABENCH_MMVIEW_CACHES:-$MMVIEW_ROOT/caches}"
export PYTHONPATH="$PWD/.runtime:$PWD/bin${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$MMVIEW_ROOT" "$MULTABENCH_MMVIEW_CACHES"
