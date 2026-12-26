"""Shared fixtures: tiny randomly initialised models, so that tests need no download."""

from __future__ import annotations

import os

import pytest
import torch


def make_tiny_gptneox(seed: int = 0, layers: int = 3, heads: int = 4, d_model: int = 64, vocab: int = 257):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(seed)
    cfg = GPTNeoXConfig(
        hidden_size=d_model, num_hidden_layers=layers, num_attention_heads=heads,
        intermediate_size=2 * d_model, vocab_size=vocab, rotary_pct=0.25, rotary_emb_base=10000,
        max_position_embeddings=256, use_parallel_residual=True,
    )
    model = GPTNeoXForCausalLM(cfg)
    # default init is so small that attention is nearly uniform; make the QK circuit matter
    with torch.no_grad():
        for block in model.gpt_neox.layers:
            block.attention.query_key_value.weight.mul_(8.0)
            block.attention.query_key_value.bias.normal_(0.0, 0.5)
    from dauerfeuer.adapters import freeze

    return freeze(model)


def make_tiny_qwen3(seed: int = 0, layers: int = 3, heads: int = 4, kv_heads: int = 2, d_model: int = 64,
                    head_dim: int = 16, vocab: int = 257):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        hidden_size=d_model, num_hidden_layers=layers, num_attention_heads=heads,
        num_key_value_heads=kv_heads, head_dim=head_dim, intermediate_size=2 * d_model,
        vocab_size=vocab, max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg)
    with torch.no_grad():
        for block in model.model.layers:
            block.self_attn.q_norm.weight.uniform_(1.0, 3.0)
            block.self_attn.k_norm.weight.uniform_(1.0, 3.0)
    from dauerfeuer.adapters import freeze

    return freeze(model)


@pytest.fixture(scope="session")
def tiny_neox():
    return make_tiny_gptneox()


@pytest.fixture(scope="session")
def tiny_qwen():
    return make_tiny_qwen3()


@pytest.fixture()
def ids():
    g = torch.Generator().manual_seed(123)
    return torch.randint(0, 257, (3, 48), generator=g)


# --------------------------------------------------------------------------- tiny experiment
def tiny_arms():
    """One small arm of every kind (cap 20 % because a tiny head has only 32 neurons)."""
    from dauerfeuer.config import ArmSpec

    return [
        ArmSpec(name="A1", rate_cap=0.2, role="per-neuron cap"),
        ArmSpec(name="A3", rate_cap=0.2, static_bias=True, role="cap + static bias"),
        ArmSpec(name="A4r2", rate_cap=0.2, static_bias=True, dense_rank=2, role="cap + rank-2 path"),
        ArmSpec(name="K2", rate_cap=0.2, extra_neurons=3, role="capacity control"),
        ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None, role="linear refit"),
        ArmSpec(name="A2", rate_cap=None, budget_from="A1", role="budget cap"),
        ArmSpec(name="A2dense", rate_cap=None, budget_from="A1", init="ica_identity", budget_ramp_frac=0.5,
                role="budget cap, dense start"),
    ]


def tiny_cfg(name: str = "tiny", arms=None, layer: int = 1, seeds=(0, 1)):
    from dauerfeuer.config import DataCfg, EvalCfg, ExperimentCfg, ModelCfg, TrainCfg

    cfg = ExperimentCfg(
        name=name,
        model=ModelCfg(name="tiny-random", layer=layer),
        data=DataCfg(dataset="synthetic", seq_len=32, train_tokens=24 * 32, stream_val_seqs=6, eval_docs=5,
                     eval_min_tokens=64, eval_offsets=[0, 16, 32]),
        arms=list(arms) if arms is not None else tiny_arms(),
        seeds=list(seeds),
        train=TrainCfg(batch_seqs=4, lr=1e-2, calib_seqs=8, calib_min_pos=4, ckpt_every=2, log_every=1,
                       max_steps=4, prefix_autocast="float32"),
        eval=EvalCfg(batch_docs=3, link_min_query_pos=8, early_pos_edges=[8, 16], neighbor_sets=4,
                     neighbor_sets_logits=2, block_docs=4, char_docs=4, paircheck_links=6,
                     paircheck_resamples=2, bootstrap_reps=200, noise_batch_sizes=[3, 2], link_chunk=64),
    )
    cfg.validate()
    return cfg


def make_pool(seq_len: int = 32, n_train: int = 24, n_val: int = 6, n_docs: int = 5, eval_len: int = 64,
              vocab: int = 257, seed: int = 0):
    import numpy as np

    from dauerfeuer.pool import TokenPool

    rng = np.random.default_rng(seed)
    return TokenPool.from_arrays(
        seq_len,
        rng.integers(0, vocab, size=(n_train, seq_len)),
        rng.integers(0, vocab, size=(n_val, seq_len)),
        rng.integers(0, vocab, size=(n_docs, eval_len)),
        manifest={"dataset": "synthetic", "separator_id": 0},
    )


def make_session(tmp_path, arch: str = "neox", cfg=None, model=None):
    """A complete ``Session`` on a tiny random model and random tokens (no network)."""
    from dauerfeuer.adapters import make_adapter
    from dauerfeuer.paths import RunPaths
    from dauerfeuer.session import Session, record_config

    cfg = cfg or tiny_cfg()
    if model is None:
        model = make_tiny_gptneox() if arch == "neox" else make_tiny_qwen3()
    paths = RunPaths.make(tmp_path, cfg.name)
    record_config(cfg, paths)
    pool = make_pool(seq_len=cfg.data.seq_len, eval_len=cfg.data.eval_min_tokens, n_docs=cfg.data.eval_docs,
                     n_val=cfg.data.stream_val_seqs, n_train=cfg.data.train_tokens // cfg.data.seq_len)
    return Session(cfg=cfg, paths=paths, device=torch.device("cpu"), model=model, tokenizer=None,
                   adapter=make_adapter(model, cfg.model.layer), pool=pool)


def make_arm_weights(sess, seed: int, spec, perturb: float = 0.05, save: bool = True):
    """An untrained replacement for one arm, stored where the pipeline expects trained weights.

    ICA-initialised student (calibrated on the held-out stream), optionally moved away from its
    initialisation by reproducible noise, folded.  Returns the ``FoldedQK``.  With
    ``spec.init == "ica_identity"`` and ``perturb=0`` the replacement equals the native maps."""
    from dauerfeuer.init_ica import build_student, fit_basis
    from dauerfeuer.neurons import save_folded

    ad = sess.adapter
    xc = ad.capture_x(sess.model, sess.pool.stream_val_ids().to(sess.device)).reshape(-1, ad.geometry.d_model)
    basis = None if spec.init == "random" else fit_basis(ad, xc, seed=seed, max_iter=15)
    student, _ = build_student(spec, ad, basis, xc, seed)
    if perturb:
        gen = torch.Generator().manual_seed(1000 + seed)
        centers = {s: student.side(s).x_center.clone() for s in ("q", "k")}
        for s in ("q", "k"):  # perturb in the uncentred form (function-preserving round trip)
            student.side(s).set_center(torch.zeros_like(centers[s]))
        with torch.no_grad():
            for p in student.parameters():
                p.add_(perturb * p.abs().mean() * torch.randn(p.shape, generator=gen))
        for s in ("q", "k"):
            student.side(s).set_center(centers[s])
    folded = student.eval().fold()
    if save:
        save_folded(str(sess.paths.weights(seed, spec.name)), folded, {"arm": spec.name, "seed": str(seed)})
    return folded


def pytest_collection_modifyitems(config, items):
    """Skip the tests marked ``network`` while ``HF_HUB_OFFLINE`` is set to a true value (as
    huggingface_hub reads it: 1, ON, YES or TRUE): they ask the Hugging Face hub, which is then
    switched off; the skip message says so."""
    if os.environ.get("HF_HUB_OFFLINE", "").strip().upper() not in ("1", "ON", "YES", "TRUE"):
        return
    skip = pytest.mark.skip(reason="needs the Hugging Face hub, but HF_HUB_OFFLINE is set")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)
