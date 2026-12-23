import json

import numpy as np
import pytest

from download_embeddings import MulTaBenchDatasetID, plan, restore
from mmview_codec import pack
from multabench.embeddings.hub import read_embeddings


def test_inventory():
    jobs = plan(list(MulTaBenchDatasetID), ["small", "large"], range(6))
    assert len({job.path for job in jobs}) == len(jobs) == 1164
    assert sum(job.fold is not None for job in jobs) == 960


@pytest.mark.parametrize("compressed", [True, False])
def test_restore(tmp_path, compressed):
    dataset = MulTaBenchDatasetID.BIN_TEXT_FAKE_JOB_POSTING
    jobs = plan([dataset], ["small"], [0])
    assert len(jobs) == 2
    job, = [j for j in jobs if j.fold == 0]
    source = tmp_path / "source" / job.path
    source.mkdir(parents=True)
    info = dict(dataset=dataset.name, encoder="e5-small-mmview", size="10k",
                fold=0, seeds=list(range(42, 50)), features=["text"])
    (source / "meta.json").write_text(json.dumps(info))
    data = np.ones((1, 8, 384), dtype=np.float32)
    raw = source / "embeddings.npz"
    np.savez(raw, inputs_utf8=np.array([65], dtype=np.uint8),
             inputs_offsets=np.array([0, 1]), embeddings=data)
    if compressed:
        pack(raw, source / "embeddings.mmz.zst")
        raw.unlink()
    files = {job.path + "/" + f.name for f in source.iterdir()}
    root = tmp_path / "cache"
    restore(job, root, files, (tmp_path / "source").joinpath)
    restore(job, root, files, lambda _: pytest.fail("downloaded twice"))
    cache = read_embeddings(root / job.path)
    np.testing.assert_array_equal(cache.embeddings, data)
    with pytest.raises(ValueError, match="expected fold"):
        restore(next(j for j in plan([dataset], ["small"], [1]) if j.fold == 1),
                root, files, lambda _: source / "meta.json")
