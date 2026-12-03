"""Testy extrakce embeddingů a úloh nad nimi."""

import numpy as np
import pandas as pd
import pytest
import torch

from dnalm.embeddings import embed, kmer_profile, load_run, rc_metrics, ridge_r2
from dnalm.models.factory import build_model
from dnalm.tokenizers import build_tokenizer

TINY = {"name": "tiny", "hidden_size": 32, "num_layers": 4, "num_heads": 2, "intermediate_size": 64}


@pytest.fixture
def model_tok():
    torch.manual_seed(0)
    tok = build_tokenizer({"name": "kmer3", "type": "kmer", "k": 3})
    return build_model(TINY, tok, window_bp=256).eval(), tok


def test_embed_shapes_and_keys(model_tok):
    model, tok = model_tok
    E = embed(model, tok, ["ACGT" * 30, "GGCA" * 20, "TTAG" * 25], batch_size=2, device="cpu")
    assert set(E) == {"mean_last", "cls_last", "mean_mid", "cls_mid"}
    assert all(v.shape == (3, 32) and v.dtype == np.float32 for v in E.values())
    assert not np.allclose(E["mean_last"], E["mean_mid"])


def test_padding_does_not_change_embedding(model_tok):
    """Okno samo a v dávce s delším oknem (tedy s [PAD]) musí mít stejný embedding."""
    model, tok = model_tok
    short, long = "ACGTTGCA" * 8, "GATTACA" * 30
    alone = embed(model, tok, [short], device="cpu")
    padded = embed(model, tok, [short, long], device="cpu")
    for k in alone:
        np.testing.assert_allclose(alone[k][0], padded[k][0], atol=1e-5)


def test_kmer_profile():
    X = kmer_profile(["AAAAA", "ACGTN"], k=2)
    assert X.shape == (2, 16)
    np.testing.assert_allclose(X.sum(1), 1.0)
    assert X[0, 0] == 1.0  # samé AA


def test_ridge_r2_learns_linear_target():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 10))
    y = X @ rng.normal(size=10) + 0.05 * rng.normal(size=400)
    r2, _ = ridge_r2(X[:300], y[:300], X[300:], y[300:])
    assert r2 > 0.95


def test_rc_metrics():
    rng = np.random.default_rng(1)
    E = rng.normal(size=(50, 16))
    same = rc_metrics(E, E)
    assert same["cos_rc"] == pytest.approx(1.0) and same["rc_top1"] == 1.0
    other = rc_metrics(E, rng.normal(size=(50, 16)))
    assert abs(other["cos_rc"]) < 0.3 and other["cos_random"] < same["cos_rc"]


def test_embed_probe_end_to_end(data_root, tmp_path):
    """Natrénuje malinký model a pustí na něj celý skript embed_probe."""
    import importlib.util
    import os

    from dnalm.pretrain import train
    from test_pretrain import run_cfg

    train(run_cfg(budget_nt=256 * 8 * 5), P=data_root, out_dir=str(data_root.checkpoints / "S_tiny"), verbose=False)
    spec = importlib.util.spec_from_file_location(
        "embed_probe", os.path.join(os.path.dirname(__file__), "..", "scripts", "embed_probe.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--n", "6", "--batch", "4", "--window", "256"])
    out = data_root.results("embeddings")
    probes = pd.read_csv(out / "probes.csv")
    assert set(probes.run) == {"4mer_profile", "S_tiny"}
    assert len(probes[probes.run == "S_tiny"]) == 2 * 2 * 2  # pooling × vrstva × cíl
    assert len(pd.read_csv(out / "rc.csv")) == 4
    assert (out / "S_tiny.npz").exists()
    mod.main(["--n", "6", "--batch", "4", "--window", "256"])  # druhé spuštění z uložených embeddingů


from test_pretrain import data_root  # noqa: E402,F401  (fixture se sdíleným malým genomem)
