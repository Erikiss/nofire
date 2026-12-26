# Konstante Anteile von q und k in Pythia-410m, Schicht 10 (Nachrechnung zu docs/entscheidungen.md,
# Zeile "native Q/K-Biases"; Auftrag, Abschnitt "Meine Überlegungen": "Pythia hat dafür nur seine
# nativen Q/K-Biases").
#
# Read-only. Splits the content-independent part of q and k (before the rotation) into the native bias,
# W·beta (LayerNorm bias) and W·(gamma ⊙ mean of the normalized input), per rotary plane block (16 dims)
# and the 48 non-rotary dims, and reports each part's share of the centred logits.
# Model and data are the pinned revisions of configs/pythia410m_core.yaml, read from the Hugging Face
# cache (paths P and D below); 6 sequences of 1 024 tokens of the validation file.
# Run: python checks/charakterisierung/rope_konstante.py > checks/charakterisierung/rope_konstante.txt
import io, json, sys
import torch, zstandard
from transformers import AutoTokenizer, GPTNeoXForCausalLM

torch.set_grad_enabled(False)
torch.set_num_threads(4)
P = "/root/.cache/huggingface/hub/models--EleutherAI--pythia-410m/snapshots/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"
D = "/root/.cache/huggingface/hub/datasets--monology--pile-uncopyrighted/snapshots/3be90335b66f24456a5d6659d9c8d208c0357119/val.jsonl.zst"
L, T, NSEQ = 10, 1024, 6
tok = AutoTokenizer.from_pretrained(P)
model = GPTNeoXForCausalLM.from_pretrained(P, dtype=torch.float32, attn_implementation="eager").eval()
cfg = model.config
print("rope_parameters:", getattr(cfg, "rope_parameters", None))
seqs = []
with open(D, "rb") as fh:
    text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
    for line in text:
        ids = tok(json.loads(line)["text"])["input_ids"]
        if len(ids) >= T:
            seqs.append(ids[:T])
        if len(seqs) >= NSEQ:
            break
ids = torch.tensor(seqs)
att = model.gpt_neox.layers[L].attention
cap = {"x": [], "A": []}
def pre(mod, args, kwargs):
    cap["x"].append((args[0] if args else kwargs["hidden_states"]).detach().clone())
def post(mod, args, kwargs, output):
    cap["A"].append(output[1].detach().clone())
hk = att.register_forward_pre_hook(pre, with_kwargs=True)
hk2 = att.register_forward_hook(post, with_kwargs=True)
for bi in range(ids.shape[0]):
    model.gpt_neox(ids[bi:bi + 1])
hk.remove(); hk2.remove()
A_model = torch.cat(cap["A"], 0)       # (B, H, T, T), float32
x = torch.cat(cap["x"], 0).double()    # (B, T, 1024), output of input_layernorm
B = x.shape[0]
ln = model.gpt_neox.layers[L].input_layernorm
gamma, beta = ln.weight.double(), ln.bias.double()
W = att.query_key_value.weight.double().view(16, 3, 64, 1024)
bvec = att.query_key_value.bias.double().view(16, 3, 64)
print("rotary_ndims:", att.rotary_ndims, "scaling:", att.scaling)
nr = att.rotary_ndims; half = nr // 2
theta = 1.0 / (10000.0 ** (torch.arange(0, nr, 2).double() / nr))
print("theta (rad/token):", [f"{v:.3g}" for v in theta.tolist()])
print("wavelength (tokens):", [f"{v:.3g}" for v in (2 * torch.pi / theta).tolist()])
xs = x[:, 1:, :].reshape(-1, 1024)
xbar = xs.mean(0)
rms_x = xs.pow(2).sum(1).mean().sqrt()
print(f"|mean x| / rms x (pos>=1) = {xbar.norm() / rms_x:.3f}")
nbar = ((xs - beta) / gamma).mean(0)

def cplx(v):
    return torch.complex(v[..., :half], v[..., half:nr])

pos = torch.arange(T).double()
Dmat = pos[:, None] - pos[None, :]           # t - s
phase = torch.exp(1j * theta[None, None, :] * Dmat[..., None])  # (T, T, 8)
mask_valid = torch.zeros(T, T, dtype=torch.bool)
for t in range(32, T):
    mask_valid[t, 1:t + 1] = True
causal = torch.tril(torch.ones(T, T, dtype=torch.bool))

rows = []
for h in range(16):
    res = {}
    for side, c in (("q", 0), ("k", 1)):
        Wc, bc = W[h, c], bvec[h, c]
        v = x @ Wc.T + bc                      # (B, T, 64) pre-rotation
        vs = v[:, 1:, :].reshape(-1, 64)
        vbar = vs.mean(0)
        dv = vs - vbar
        parts = {"bias": bc, "W_beta": Wc @ beta, "W_gamma_nbar": Wc @ (gamma * nbar)}
        r = {}
        for name, idx in (("rot", slice(0, nr)), ("pass", slice(nr, 64))):
            r[name] = dict(
                mean=vbar[idx].norm().item(),
                fluct=dv[:, idx].pow(2).sum(1).mean().sqrt().item(),
                **{p: parts[p][idx].norm().item() for p in parts},
            )
        # position dependence of the content-independent part (rotary dims)
        bins = [(1, 8), (8, 64), (64, 256), (256, T)]
        r["drift"] = [((v[:, a:b_, :nr].reshape(-1, nr).mean(0) - vbar[:nr]).norm() / vbar[:nr].norm()).item() for a, b_ in bins]
        r["pos0_rot"] = ((v[:, 0, :nr] - vbar[:nr]).norm(dim=1).mean() / r["rot"]["fluct"]).item()
        r["pos0_pass"] = ((v[:, 0, nr:] - vbar[nr:]).norm(dim=1).mean() / r["pass"]["fluct"]).item()
        res[side] = (v, vbar, r)
    vq, qbar, rq = res["q"]
    vk, kbar, rk = res["k"]
    # constant x constant rotary kernel, function of t - s only
    cc = (cplx(qbar)[None, None, :] * cplx(kbar).conj()[None, None, :] * phase).real.sum(-1) * att.scaling
    tot = dict(V=0.0, cc=0.0, rot=0.0, pas=0.0, resid_cc=0.0, check=0.0)
    for bi in range(B):
        q, k = vq[bi], vk[bi]
        zq, zk = cplx(q), cplx(k)
        rot = (zq[:, None, :] * zk.conj()[None, :, :] * phase).real.sum(-1) * att.scaling
        pas = (q[:, nr:] @ k[:, nr:].T) * att.scaling
        full = rot + pas
        # self-check against the model's attention weights
        lg = full.masked_fill(~causal, float("-inf"))
        A_mine = torch.softmax(lg, dim=-1)
        tot["check"] = max(tot["check"], (A_mine - A_model[bi, h].double()).abs().max().item())
        def centred(m):
            m = m.masked_fill(~mask_valid, 0.0)
            cnt = mask_valid.sum(1, keepdim=True).clamp(min=1)
            mu = m.sum(1, keepdim=True) / cnt
            return (m - mu).masked_fill(~mask_valid, 0.0)
        fc, rc, pc, ccc = centred(full), centred(rot), centred(pas), centred(cc)
        tot["V"] += fc.pow(2).sum().item()
        tot["rot"] += (fc * rc).sum().item()
        tot["pas"] += (fc * pc).sum().item()
        tot["cc"] += (fc * ccc).sum().item()
        tot["resid_cc"] += (fc - ccc).pow(2).sum().item()
    rows.append((h, rq, rk, tot))

print("\nmax |A_mine - A_model| over heads/seqs:", max(r[3]["check"] for r in rows))
print("\nPer head: rotary dims (16) of q and k, pre-rotation. mean = |content-independent part|, fluct = rms of content part")
print("head | q_rot mean fluct | bias Wbeta Wgn | k_rot mean fluct | bias Wbeta Wgn | share of centred logit var: rot pass cc | R2(cc only)")
for h, rq, rk, t in rows:
    q, k = rq["rot"], rk["rot"]
    print(f"{h:2d} | {q['mean']:6.2f} {q['fluct']:6.2f} | {q['bias']:5.2f} {q['W_beta']:5.2f} {q['W_gamma_nbar']:5.2f} | "
          f"{k['mean']:6.2f} {k['fluct']:6.2f} | {k['bias']:5.2f} {k['W_beta']:5.2f} {k['W_gamma_nbar']:5.2f} | "
          f"{t['rot']/t['V']:5.2f} {t['pas']/t['V']:5.2f} {t['cc']/t['V']:5.2f} | {1 - t['resid_cc']/t['V']:6.2f}")
print("\nPass dims (48): head | q mean fluct | k mean fluct | k pos0 offset / fluct (rot, pass)")
for h, rq, rk, t in rows:
    print(f"{h:2d} | {rq['pass']['mean']:6.2f} {rq['pass']['fluct']:6.2f} | {rk['pass']['mean']:6.2f} {rk['pass']['fluct']:6.2f} | {rk['pos0_rot']:5.2f} {rk['pos0_pass']:5.2f}")
print("\nDrift of content-independent rotary part with position (|mean(bin) - mean| / |mean|), bins 1-7, 8-63, 64-255, 256-1023")
for h, rq, rk, t in rows:
    print(f"{h:2d} q:", " ".join(f"{d:5.2f}" for d in rq["drift"]), "  k:", " ".join(f"{d:5.2f}" for d in rk["drift"]))
