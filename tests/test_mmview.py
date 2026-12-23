import copy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from pandas import DataFrame, Series

from multabench.benchmark.runs import Run
from multabench.benchmark.splits import Size
from multabench.encoders.constants import TextEncoder

from multabench.datasets.all_datasets import MulTaBenchDatasetID
from multabench.embeddings.hub import CACHED_ENCODERS, DEFAULT_ENCODERS, embeds_dataset, encoder_inputs, is_tuned
from multabench.finetune.lora import TunableEncoder
from multabench.finetune.packed_lora import IMAGE, TEXT, PrefixCache, build_packed, embed_packed, fit_packed
from multabench.finetune.train_args import LoraArgs
from multabench.interfaces.constants import MMVIEW_LAYERS, MMViewCache
from multabench.interfaces.mmview import (CACHE_DIR_ENV, MMVIEW_MODELS, N_VIEWS, SEEDS, MMView4KumoTabular,
                                         combine, default_members, view_slot)

TEXT_DATASET, IMAGE_TEXT = MulTaBenchDatasetID.BIN_TEXT_FAKE_JOB_POSTING, MulTaBenchDatasetID.MUL_IMAGE_PETFINDER
CPU = torch.device("cpu")


def test_systems_and_caches():
    assert {m.SHORT_NAME: m.MODEL_NAME for m in MMVIEW_MODELS}["mmview4tabpfn3p5"] == "MMView4-TabPFN-3.5"
    from benchmark import SHORT2MODELS
    expected = {f"mmview{k}{head}" for head in ("iclv2", "kumo", "tabpfn3p5") for k in range(9)}
    assert len(MMVIEW_MODELS) == 27 and {m.SHORT_NAME for m in MMVIEW_MODELS} == expected
    assert expected <= set(SHORT2MODELS) and SEEDS[0] == 42
    assert all(c in CACHED_ENCODERS and c not in DEFAULT_ENCODERS and is_tuned(c) == c.endswith("-mmview")
               for c in MMViewCache)
    assert embeds_dataset(MMViewCache.E5_SMALL_MMVIEW, TEXT_DATASET)
    assert not embeds_dataset(MMViewCache.E5_SMALL_MMVIEW, IMAGE_TEXT)
    assert embeds_dataset(MMViewCache.E5_LARGE_LAYERS, IMAGE_TEXT) and embeds_dataset(MMViewCache.DINO_SMALL_MMVIEW,
                                                                                     IMAGE_TEXT)
    assert encoder_inputs(MMViewCache.E5_SMALL_LAYERS, "title", ["a"]) == ["passage: title: a"]
    assert MMVIEW_LAYERS[MMViewCache.E5_LARGE_LAYERS] == tuple(range(24, 16, -1))


@pytest.mark.parametrize("k", [0, 4, 8])
def test_views_take_k_adapters_then_layers(k):
    assert [view_slot(v, k, True, 8) for v in range(8)] == [(True, v) for v in range(k)] + [(False, i) for i in
                                                                                             range(8 - k)]
    assert [view_slot(v, k, True, 2) for v in range(8)][k:] == [(False, i % 2) for i in range(8 - k)]
    assert [view_slot(v, k, False, 8) for v in range(8)][:k] == [(False, 0)] * k


def test_runs_need_the_cache_directory(monkeypatch):
    monkeypatch.delenv(CACHE_DIR_ENV, raising=False)
    assert CACHE_DIR_ENV in MMView4KumoTabular.env_error()


def _packed(kind):
    from transformers import BertConfig, BertModel, DINOv3ViTConfig, DINOv3ViTModel
    torch.manual_seed(0)
    if kind == TEXT:
        base = BertModel(BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=4, num_attention_heads=2,
                                    intermediate_size=32, max_position_embeddings=32)).eval()
        modules = lambda l: [f"encoder.layer.{l}.attention.self.query", f"encoder.layer.{l}.output.dense"]
    else:
        base = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=16, num_hidden_layers=4, num_attention_heads=2,
                                              intermediate_size=32, image_size=32, patch_size=8,
                                              num_register_tokens=2)).eval()
        modules = lambda l: [f"layer.{l}.attention.q_proj", f"layer.{l}.mlp.up_proj"]
    encoder = TunableEncoder(lambda: copy.deepcopy(base), modules, None, None)
    model = build_packed(encoder, kind, [42, 43, 44], LoraArgs(learning_rate=1e-2, epochs=5, layers=2, batch_size=16),
                         d_output=3, device=CPU)
    with torch.no_grad():  # non-zero B, so the adapters matter
        for name in model.adapted:
            model.backbone.get_submodule(name).lora_B.normal_()
    return model, base


def _text_inputs(sequences):
    lengths = np.array([len(s) for s in sequences])

    def inputs(ids):
        tokens = torch.zeros(len(ids), int(lengths[ids].max()), dtype=torch.long)
        for j, i in enumerate(ids):
            tokens[j, :lengths[i]] = torch.tensor(sequences[i])
        return {"input_ids": tokens, "attention_mask": (tokens > 0).long()}
    return inputs, lengths


@pytest.mark.parametrize("kind", [TEXT, IMAGE])
def test_packed_copies_equal_their_own_lora_model(kind):
    from peft import LoraConfig, get_peft_model
    model, base = _packed(kind)
    if kind == TEXT:
        inputs, lengths = _text_inputs([[1, 5, 7, 2], [1, 9, 2], [1, 3, 4, 6, 8, 2]])
    else:
        pixels, lengths = torch.randn(5, 3, 32, 32), None
        inputs = lambda ids: {"pixel_values": pixels[ids]}
    n, ids = (5, np.arange(5)) if lengths is None else (3, np.arange(3))
    cache = PrefixCache(model, inputs, n, CPU, lengths, rows_per_batch=3)
    with torch.no_grad():
        packed = model.features(cache.captured(ids), torch.arange(3))
    for k in range(3):
        peft = get_peft_model(copy.deepcopy(base), LoraConfig(r=16, lora_alpha=32, target_modules=model.adapted)).eval()
        with torch.no_grad():
            for name in model.adapted:
                peft.base_model.model.get_submodule(name).lora_A["default"].weight.copy_(
                    model.backbone.get_submodule(name).lora_A[k])
                peft.base_model.model.get_submodule(name).lora_B["default"].weight.copy_(
                    model.backbone.get_submodule(name).lora_B[k])
            last = peft(**inputs(ids)).last_hidden_state
        mask = inputs(ids)["attention_mask"].unsqueeze(-1).float() if kind == TEXT else None
        expected = last[:, 0] if kind == IMAGE else (last * mask).sum(1) / mask.sum(1)
        torch.testing.assert_close(packed[k], expected, atol=1e-5, rtol=1e-4)


def test_fine_tune_is_the_same_with_the_frozen_layers_rerun():
    rng = np.random.default_rng(0)
    inputs, lengths = _text_inputs([[1, *rng.integers(3, 50, size=rng.integers(2, 8)), 2] for _ in range(60)])
    labels, items, out = torch.from_numpy(lengths % 3), np.arange(60), []
    for rerun in (False, True):
        model, _ = _packed(TEXT)
        cache = PrefixCache(model, inputs, 60, CPU, lengths)
        if rerun:
            cache.store = None
        stats = fit_packed(model, cache, items[:45], labels[:45], items[45:], labels[45:],
                           LoraArgs(learning_rate=1e-2, epochs=5, layers=2, batch_size=16), 42, log=lambda s: None)
        assert all(np.isfinite(stats["best_val_loss"]))
        out.append(embed_packed(model, cache, items, l2_normalize=True))
    assert out[0].shape == (60, 3, 16)
    np.testing.assert_allclose(out[0], out[1], atol=1e-4)


@pytest.mark.parametrize("classification", [False, True])
def test_tabicl_member_partition(classification):
    from tabicl.sklearn.preprocessing import EnsembleGenerator
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 19))
    y = np.arange(len(x)) % 5 if classification else rng.normal(size=len(x))

    def fit():
        return EnsembleGenerator(classification=classification, n_estimators=8, random_state=42).fit(x, y)

    whole = fit()
    methods = whole.norm_methods_
    for v in range(N_VIEWS):
        with default_members(v, N_VIEWS):
            part = fit()
        method = methods[v % len(methods)]
        for field in ("ensemble_configs_", "feature_shuffles_") + (("class_shuffles_",) if classification else ()):
            group = getattr(part, field)
            assert list(group) == [method] and len(group[method]) == 1
            assert group[method][0] == getattr(whole, field)[method][v // len(methods)]


@pytest.mark.parametrize("classes", [2, 5, 13])
def test_geometric_matches_mean_logits(classes):
    from scipy.special import softmax
    logits = np.random.default_rng(42).normal(size=(8, 24, classes))
    weights = np.arange(1, 9)
    probs = softmax(logits / 0.9, axis=-1)
    expected = softmax(np.average(logits, weights=weights, axis=0) / 0.9, axis=-1)
    if classes == 2:
        probs, expected = probs[..., 1], expected[:, 1]
    np.testing.assert_allclose(combine(probs, weights, True), expected, atol=1e-12)


@pytest.mark.parametrize("head,geometric", [("iclv2", True), ("tabpfn3p5", False), ("kumo", None)])
def test_prediction_archive(tmp_path, monkeypatch, head, geometric):
    cls = next(m for m in MMVIEW_MODELS if m.SHORT_NAME == f"mmview4{head}")
    model = object.__new__(cls)
    model.dataset, model.kwargs = TEXT_DATASET, dict(text_encoder=TextEncoder.E5_SMALL)
    model.size, model.fold = Size.TEN_K, 0
    x = DataFrame({"x": [1, 2, 3]}, index=[12, 4, 17])
    y = Series([0, 1, 0], index=x.index)
    model.views = [Mock(d_output=2, target_transformer=None) for _ in range(8)]
    if geometric is None:
        model.predict = Mock(return_value=np.array([0.3, 0.8, 0.2]))
    else:
        model.geometric, model.estimators = geometric, list(range(1, 9))
        for v, view in enumerate(model.views):
            view.predict.return_value = np.array([0.2, 0.6, 0.3]) + v / 40
    model.score_all_metrics(x, y)
    monkeypatch.setenv("MULTABENCH_MMVIEW_PREDICTIONS", str(tmp_path))
    model.save_predictions()
    run = Run(cls.SHORT_NAME, TEXT_DATASET.name, TextEncoder.E5_SMALL, None, Size.TEN_K, 0)
    with np.load(tmp_path / (run.name + ".npz")) as saved:
        np.testing.assert_array_equal(saved["rows"], x.index)
        np.testing.assert_array_equal(saved["y_true"], y)
        np.testing.assert_array_equal(saved["y_pred"], model.y_pred)
        if geometric is None:
            assert set(saved) == {"rows", "y_true", "y_pred"}
        else:
            assert saved["views"].dtype == np.float32
            assert saved["geometric"].item() == geometric
            np.testing.assert_allclose(combine(saved["views"], saved["weights"], saved["geometric"]), saved["y_pred"],
                                       atol=1e-6)


def test_train_rows_only_restrict_finetuning(monkeypatch, tmp_path):
    from multabench.embeddings import compute
    train = DataFrame({"title": ["a", "b", "c"]}, index=[21, 14, 6])
    y = Series([0, 1, 0], index=train.index)
    test = DataFrame({"title": ["d"]}, index=[8])
    dataset = SimpleNamespace(dataset_id=TEXT_DATASET, image_folder=None)
    split = SimpleNamespace(x_train=train, y_train=y, x_test=test)
    monkeypatch.setattr(compute, "split_dataset", lambda *args, **kwargs: split)
    monkeypatch.setattr(compute, "_features", lambda *args: ["title"])
    finetune = Mock(return_value=(Mock(), None, {}))
    monkeypatch.setattr(compute, "_finetune", finetune)
    encode = Mock(return_value=(list("abcd"), np.zeros((4, 1)), {}))
    monkeypatch.setattr(compute, "_encode", encode)
    write = Mock()
    monkeypatch.setattr(compute, "write_embeddings", write)
    compute.compute_embeddings(dataset, MMViewCache.E5_SMALL_MMVIEW, str(tmp_path), CPU, Size.TEN_K, 0,
                               train_rows=[2, 0])
    args = finetune.call_args.args
    assert args[1].equals(train.iloc[[2, 0]]) and args[2].equals(y.iloc[[2, 0]])
    assert list(args[-1].index) == [21, 14, 6, 8] and encode.call_args.args[0].equals(args[-1])
    assert write.call_args.kwargs["meta"]["n_train"] == 2
