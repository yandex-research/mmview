"""Integration checks for published inputs and resumable grid jobs."""
import json
from pathlib import Path
import runpy
import shlex
import subprocess
import sys

from multabench.benchmark.runs import Run
from multabench.benchmark.splits import Size

BIN = Path(__file__).resolve().parents[1] / "bin"


def test_submission_scores(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(BIN / "analysis"))
    import common

    scores = common.scores(str(tmp_path))
    assert len(scores) == 5760
    assert not scores.duplicated(common.KEY).any()
    assert set(scores.head(1).columns) >= set(common.KEY + common.COLUMNS)
    assert set(scores["head"]) == {"tabpfn3p5", "kumo"}
    assert set(scores["enc"]) == {"S", "L"}


def test_resume_requires_success_and_predictions(monkeypatch, tmp_path, capsys):
    root = tmp_path / "with spaces"
    dataset = "REG_TEXT_FIFA22_WAGES"
    out = root / "runs/iclv2-k4-S"
    out.mkdir(parents=True)
    name = Run("mmview4iclv2", dataset, "e5-small", None, Size.TEN_K, 0).name
    result = out / (name + ".json")
    script = str(BIN / "make_jobs.py")
    monkeypatch.setenv("MULTABENCH_MMVIEW_CACHES", str(root / "caches"))
    monkeypatch.setattr(sys, "argv", [script, "--root", str(root), "--datasets", dataset,
                                     "--size", "S", "--heads", "iclv2", "--folds", "0", "--ks", "4"])

    def job():
        runpy.run_path(script, run_name="__main__")
        return shlex.split(capsys.readouterr().out)

    first = job()
    assert first[first.index("--output_dir") + 1] == str(out)
    assert "--overwrite" not in first
    for status in ("error", "ok"):
        result.write_text(json.dumps({"status": status}))
        assert "--overwrite" in job()
    (out / (name + ".npz")).touch()
    assert not job()


def test_runner_reports_errors_and_finishes_queue(tmp_path):
    jobs = tmp_path / "jobs.txt"
    jobs.write_text('exit 1\necho "$CUDA_VISIBLE_DEVICES"\n')
    result = subprocess.run([sys.executable, BIN / "runner.py", jobs, "2", "--logs", tmp_path])
    assert result.returncode != 0
    assert (tmp_path / "00001.log").read_text().strip() == "2"


def test_crossfit_jobs_preserve_root(monkeypatch, tmp_path, capsys):
    script = str(BIN / "crossfit.py")
    root = tmp_path / "custom root"
    monkeypatch.setattr(sys, "argv", [script, "jobs", "finetune", "--root", str(root),
                                     "--datasets", "REG_TEXT_FIFA22_WAGES"])
    runpy.run_path(script, run_name="__main__")
    commands = [shlex.split(line) for line in capsys.readouterr().out.splitlines()]
    assert [cmd[cmd.index("--half") + 1] for cmd in commands] == ["0", "1"]
    assert all(cmd[cmd.index("--root") + 1] == str(root) for cmd in commands)


def test_regression_only_row_analysis(monkeypatch, tmp_path):
    import numpy as np
    import pandas as pd

    monkeypatch.syspath_prepend(str(BIN / "analysis"))
    monkeypatch.setenv("MMVIEW_OUTPUT", str(tmp_path / "output"))
    script = str(BIN / "analysis/rows.py")
    monkeypatch.setattr(sys, "argv", [script, "--root", str(tmp_path)])
    rng = np.random.default_rng(42)
    y = rng.normal(size=50)
    for k in (0, 4, 8):
        directory = tmp_path / "runs" / f"iclv2-k{k}-S"
        directory.mkdir(parents=True)
        (directory / "fold.json").write_text(json.dumps(
            dict(status="ok", dataset="REG_TEXT_FIFA22_WAGES", fold=0)))
        views = rng.normal(size=(8, len(y)))
        np.savez(directory / "fold.npz", y_true=y, views=views, weights=np.ones(8),
                 y_pred=views.mean(axis=0), geometric=False)
    runpy.run_path(script, run_name="__main__")
    rows = pd.read_csv(tmp_path / "output/rows/data.csv")
    assert rows.task.tolist() == ["REG"]
    assert 0 <= rows.mix_best.iloc[0] <= 1
