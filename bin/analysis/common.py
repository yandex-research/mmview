"""What the analyses share: the runs' results and predictions under a root (bin/env.sh's MMVIEW_ROOT), the board's
scores, and where each view's embeddings come from. Run the analyses from the repo root with the pipeline's python:

    source bin/env.sh; $PY bin/analysis/<name>.py

Each writes .local/analysis/<name>/data.csv, the numbers behind its claims, and prints the ones to quote.
"""
import json
import os
import sys
from glob import glob
from os.path import basename, dirname, join
from typing import Tuple

import numpy as np
import pandas as pd

REPO = dirname(dirname(dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from multabench.datasets.all_datasets import Modality, MulTaBenchDatasetID, dataset_modality  # noqa: E402
from multabench.interfaces.mmview import N_VIEWS, combine, view_slot  # noqa: E402,F401

ROOT = os.environ.get("MMVIEW_ROOT", "")
# The 5,760 runs behind the board's MMView entries (Kumo-Tabular and TabPFN-3.5, K = 0, 4, 8, small and large).
BOARD = join(REPO, "exp", "board", "mmview_runs.csv")
HEADS = {"iclv2": "TabICLv2", "tabpfn3p5": "TabPFN-3.5", "kumo": "Kumo-Tabular"}
KEY = ["head", "k", "enc", "dataset", "fold"]
TEXT_LAYERS, IMAGE_LAYERS = 8, 2


def runs(root: str = ROOT) -> pd.DataFrame:
    """One row per run JSON under <root>/runs/<head>-k<K>-<S|L>/, with its head, k, enc and the path of its npz."""
    rows = []
    for path in sorted(glob(join(root, "runs", "*", "*.json"))):
        head, k, enc = basename(dirname(path)).rsplit("-", 2)
        with open(path) as f:
            rows.append(dict(json.load(f), head=head, k=int(k[1:]), enc=enc, npz=path[:-5] + ".npz"))
    if not rows:
        return pd.DataFrame(columns=KEY + ["status", "npz"])
    return pd.DataFrame(rows)


def board() -> pd.DataFrame:
    """The board's MMView runs, keyed as runs()."""
    df = pd.read_csv(BOARD)
    names = {f"MMView{k}-{name}": (head, k) for head, name in HEADS.items() for k in range(N_VIEWS + 1)}
    df["head"], df["k"] = zip(*df["model"].map(names))
    return df.assign(enc=df["encoding"].str[-1])


def predictions(run: pd.Series) -> dict:
    with np.load(run["npz"]) as npz:
        return dict(npz)


def source(dataset: str, k: int, view: int) -> Tuple:
    """What view `view` reads at K = k, per kind of column: ("adapter", copy) or ("layer", slot). Two runs' views with
    the same slot and source are the same model on the same input."""
    modality = dataset_modality(MulTaBenchDatasetID[dataset])
    name = lambda slot: ("adapter" if slot[0] else "layer", slot[1])
    text = name(view_slot(view, k, modality == Modality.TEXT, TEXT_LAYERS)) if modality.has_text else None
    image = name(view_slot(view, k, True, IMAGE_LAYERS)) if modality.has_images else None
    return text, image


def error(task: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The board's error of predictions as saved: 1 - AUC (BIN), log loss (MUL), RMSE (REG)."""
    from multabench.benchmark.metrics import score
    from multabench.datasets.objects import SupervisedTask
    kinds = {"BIN": SupervisedTask.BINARY, "MUL": SupervisedTask.MULTICLASS, "REG": SupervisedTask.REGRESSION}
    return score(kinds[task], y_true=y_true, y_pred=y_pred).test_error


# ---------------------------------------------------------------------------------------------- scores and tests
COLUMNS = ["test_error", "train_time_per_1k_s", "inference_time_per_1k_s", "n_train", "n_test", "gpu_type"]


def scores(root: str = ROOT) -> pd.DataFrame:
    """Every MMView run's error and times: the runs under root, and the board's for the systems not run again."""
    old = board()
    old = old[old["status"] == "ok"][KEY + COLUMNS].assign(source="board")
    new = runs(root) if root else pd.DataFrame()
    if len(new):
        new = new[new["status"] == "ok"][KEY + COLUMNS].assign(source="run")
    return pd.concat([new, old], ignore_index=True).drop_duplicates(KEY, keep="first")


def official() -> pd.DataFrame:
    """The board's own runs, each with its entry, e.g. "TabPFN-3.5 (TAR-S)"."""
    from multabench.leaderboard import export
    runs_ = export.load_entries()
    return runs_[runs_["status"] == "ok"]


def dataset_errors(df: pd.DataFrame, folds: int = 6) -> pd.Series:
    """Mean error over the folds per dataset, for the datasets with all their folds."""
    grouped = df.groupby("dataset")["test_error"]
    return grouped.mean()[grouped.count() == folds]


def paired(a: pd.Series, b: pd.Series) -> dict:
    """a against b on the index they share (datasets, or dataset and fold), errors, so lower wins: wins, losses, the
    median of a's error relative to b's minus 1, and two-sided Wilcoxon and sign-test p-values (ties left out)."""
    from scipy.stats import binomtest, wilcoxon
    both = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    gap = both["a"] - both["b"]
    wins, losses, nonzero = int((gap < 0).sum()), int((gap > 0).sum()), gap[gap != 0]
    return dict(n=len(both), wins=wins, losses=losses,
                median_relative=float((gap / both["b"]).median()) if len(both) else np.nan,
                p_wilcoxon=float(wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0,
                p_sign=float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0)


# ---------------------------------------------------------------------------------------------- views
def cell(runs_: pd.DataFrame, head: str, enc: str, dataset: str, fold: int):
    """The saved views of one head on one dataset fold, from its K runs: adapter[v], slot v reading adapter v, and
    layer[(v, j)], slot v reading the frozen layers of rank j from the top (what it reads at K = v - j); with the
    targets, each slot's weight, the pooling rule, the task, and each run's own predictions by K. None without views."""
    rows = runs_[(runs_["head"] == head) & (runs_["enc"] == enc) & (runs_["dataset"] == dataset)
                 & (runs_["fold"] == fold) & (runs_["status"] == "ok")]
    out = dict(adapter={}, layer={}, y_pred={}, task=dataset[:3], head=head, enc=enc, dataset=dataset, fold=fold)
    for _, run in rows.iterrows():
        saved = predictions(run)
        if "views" not in saved:
            return None
        out.update(y_true=saved["y_true"], weights=saved["weights"], geometric=bool(saved["geometric"]))
        out["y_pred"][run["k"]] = saved["y_pred"]
        for view in range(N_VIEWS):
            if view < run["k"]:
                out["adapter"][view] = saved["views"][view]
            else:
                out["layer"][(view, view - run["k"])] = saved["views"][view]
    return out if out["y_pred"] else None


def members(cell_: dict, slots) -> np.ndarray:
    """The 8 views of the run whose adapter views sit in `slots`, the other slots reading the frozen layers from the
    top down in slot order: for slots 0..K-1 the official run at K, for any other choice a run nobody made. Each view
    keeps its slot, so it is the same ensemble member on the same embeddings as in the run that saved it."""
    frozen = [view for view in range(N_VIEWS) if view not in slots]
    return np.stack([cell_["adapter"][view] if view in slots else cell_["layer"][(view, frozen.index(view))]
                     for view in range(N_VIEWS)])


def pooled(cell_: dict, slots) -> np.ndarray:
    """Those views pooled as their head pools its members."""
    return combine(members(cell_, slots), cell_["weights"], cell_["geometric"])


def probabilities(task: str, predictions_: np.ndarray) -> np.ndarray:
    """(..., rows, classes) for a classifier's predictions, binary ones being saved as P(class 1)."""
    return np.stack([1 - predictions_, predictions_], axis=-1) if task == "BIN" else predictions_


def residuals(task: str, y_true: np.ndarray, predictions_: np.ndarray) -> np.ndarray:
    """(..., rows, outputs): probabilities minus the one-hot label, or the regression error in units of sd(y). Their
    mean squared norm is the Brier score, or the MSE over var(y)."""
    if task == "REG":
        return ((predictions_ - y_true) / (float(np.std(y_true)) or 1.0))[..., None]
    probs = probabilities(task, np.asarray(predictions_, dtype=np.float64))
    return probs - np.eye(probs.shape[-1])[y_true.astype(int)]


def cells(runs_: pd.DataFrame, heads=("tabpfn3p5", "iclv2"), ks=None):
    """Every (head, enc, dataset, fold) of these heads that has an ok run at each K of ks (default: the K it has)."""
    ok = runs_[(runs_["status"] == "ok") & runs_["head"].isin(heads)]
    for key, group in ok.groupby(["head", "enc", "dataset", "fold"]):
        if ks is None or set(ks) <= set(group["k"]):
            yield key


# ---------------------------------------------------------------------------------------------- figures
# Categorical order, checked with the dataviz palette validator on a light surface (the green needs its labels).
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
HEAD_COLOR = {"tabpfn3p5": PALETTE[0], "iclv2": PALETTE[1], "kumo": PALETTE[2]}
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#a9a8a2"


def figure(rows: int = 1, columns: int = 1, width: float = 3.2, height: float = 2.4, **kwargs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
    fig, axes = plt.subplots(rows, columns, figsize=(width * columns, height * rows), squeeze=False,
                             constrained_layout=True, **kwargs)
    return fig, axes


def gap_panel(ax, a: pd.Series, b: pd.Series, title: str = ""):
    """One bar per dataset, sorted: a's error relative to b's, in percent; below zero a wins. The W-L count and the
    median are written in the panel's empty corner."""
    both = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    gap = ((both["a"] / both["b"] - 1) * 100).sort_values().clip(-50, 50)
    ax.bar(range(len(gap)), gap, width=0.8, color=[PALETTE[0] if g < 0 else PALETTE[1] if g > 0 else MUTED for g in gap])
    ax.axhline(0, color=INK2, linewidth=0.8)
    test = paired(a, b)
    ax.text(0.03, 0.97, f"{test['wins']}-{test['losses']}\nmedian {test['median_relative'] * 100:+.1f}%",
            transform=ax.transAxes, va="top", ha="left", color=INK)
    if title:
        ax.set_title(title, color=INK, loc="left")
    ax.set_xticks([])
    ax.grid(axis="x", visible=False)


def save(name: str, df: pd.DataFrame, fig=None) -> str:
    """.local/analysis/<name>/data.csv and, with a figure, plot.pdf."""
    out = join(os.environ.get("MMVIEW_OUTPUT", join(REPO, ".local", "analysis")), name)
    os.makedirs(out, exist_ok=True)
    df.to_csv(join(out, "data.csv"), index=False, float_format="%.8g")
    if fig is not None:
        import matplotlib.pyplot as plt
        fig.savefig(join(out, "plot.pdf"))
        plt.close(fig)
    print(f"{out}: {len(df)} rows" + (", plot.pdf" if fig is not None else ""))
    return out
