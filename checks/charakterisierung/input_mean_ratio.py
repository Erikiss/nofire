"""|mean x| / rms|x| of the layer input the neurons read (output of input_layernorm), per layer,
on held-out stream sequences of the format-2 pool."""
import os
import sys

import torch

os.environ.setdefault("DAUERFEUER_DATA_ROOT", sys.argv[2])
from dauerfeuer.adapters import make_adapter
from dauerfeuer.config import load_config
from dauerfeuer.session import open_session

cfg = load_config(sys.argv[1])
torch.set_num_threads(2)
sess = open_session(cfg, sys.argv[3], device="cpu", self_check=False)
ids = sess.pool.stream_val_ids()[:16]
for layer in [int(v) for v in sys.argv[4].split(",")]:
    ad = make_adapter(sess.model, layer)
    with torch.no_grad():
        x = ad.capture_x(sess.model, ids).double().flatten(0, 1)
    xbar = x.mean(0)
    print(f"layer {layer}: |mean x| / rms|x| = {float(xbar.norm() / x.pow(2).sum(1).mean().sqrt()):.3f} "
          f"(tokens {x.shape[0]}, ||mean x||_1 = {float(xbar.abs().sum()):.1f})", flush=True)
