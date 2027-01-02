"""Fixed-layer native head classes for the Pythia size comparison."""

from __future__ import annotations

import numpy as np
import torch

from . import characterize as ch, measure
from .session import Session
from .utils import log


def _partition(distance, position):
    """Use the primary thresholds even when a class is empty."""
    classes = ch._classify(distance, position, ch.POSITIONAL_MIN_R2, ch.CONTENT_MAX_R2_POS)
    groups = {"all": list(range(len(classes))), "positional": [], "content": [], "mixed": []}
    heads = []
    for h, group in enumerate(classes):
        groups[group].append(h)
        heads.append(dict(head=h, group=group,
                          r2_dist=float(distance[h]) if np.isfinite(distance[h]) else None,
                          r2_pos=float(position[h]) if np.isfinite(position[h]) else None))
    return dict(groups=groups, heads=heads)


@torch.no_grad()
def classify(sess: Session) -> dict:
    """The primary R² pass of characterize_model, without layer selection or static maps.

    Batch the native prefix as in the 410M characterization, then compute the
    score map for one document at a time. No fitted arm enters this assignment.
    """
    adapter, layer = sess.adapter, sess.cfg.model.layer
    if sess.model.training or adapter.geometry.layer != layer:
        raise ValueError("Expected the frozen native model and its configured layer")
    ids = ch._char_documents(sess)
    if len(ids) < 2:
        raise ValueError("Cross-validation needs at least two documents")
    key_min, query_min = ch.raw_window("primary", sess.cfg.eval.link_min_query_pos)
    stats = ch.DistanceR2(adapter.geometry.n_q_heads, ids.shape[1], key_min, query_min, sess.device)
    with ch.exact_matmul():
        error = ch._check_adapters(sess.model, [layer], ids[:1].to(sess.device), sess.device)[layer]
        for sl, batch in measure.batches(ids, sess.cfg.eval.batch_docs, sess.device):
            x = adapter.capture_x(sess.model, batch)
            for i, doc in enumerate(x.split(1)):
                scores = ch.attention_maps(adapter, adapter.native_q(doc), adapter.native_k(doc))[0]
                stats.update(scores, (sl.start + i) % 2)
                del scores
            log(f"Native Heads, Schicht {layer}: {sl.stop}/{len(ids)} Dokumente")

    return dict(layer=layer, n_docs=len(ids), seq_len=ids.shape[1], window_offset=0,
                key_min=key_min, query_min=query_min, fold_rule=ch.FOLD_RULE,
                positional_min=ch.POSITIONAL_MIN_R2, content_max=ch.CONTENT_MAX_R2_POS,
                adapter_relative_error=error, **_partition(stats.r2().numpy(), stats.r2_pos().numpy()))
