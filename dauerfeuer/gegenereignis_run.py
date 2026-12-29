"""Forward passes for counterfactual token sequences. Caches never cross documents."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch

from .gegenereignis_tokens import KS, TRAIL, accounts, best, branches, cells, stacks


def fork(cache, count, stop):
    from transformers import DynamicCache

    result = DynamicCache()
    for index in range(len(cache)):
        if hasattr(cache, "layers"):
            kv = cache.layers[index].keys, cache.layers[index].values
        else:
            kv = cache[index]
        key, value = (x[:, :, :stop].expand(count, -1, -1, -1) for x in kv)
        result.update(key, value, index)
    return result


def batch(paths, device):
    """Right align suffixes. Mask padding AND unused parts of the canonical KV."""
    width = max(len(seq) for _, seq, _ in paths)
    past = max(i for i, _, _ in paths)
    mask = np.zeros((len(paths), past + width), dtype=bool)
    tokens = np.zeros((len(paths), width), dtype=np.int64)
    pos = np.zeros_like(tokens)
    for j, (i, seq, positions) in enumerate(paths):
        mask[j, :i] = True
        mask[j, -len(seq):] = True
        tokens[j, -len(seq):] = seq
        pos[j, -len(seq):] = positions
    return tuple(torch.as_tensor(v, device=device) for v in (tokens, pos, mask))


class Reader:
    def __init__(self, model, vocab, dense=None, groups=None):
        self.model, self.vocab = model, vocab
        self.dense, self.groups = dense, groups
        self.device = model.device
        self.body = model.model if groups else model.gpt_neox
        self.head = model.get_output_embeddings()
        self.norm = self.body.norm if groups else self.body.final_layer_norm

    def forward(self, paths, cache=None, keep=None, attribution=False):
        """The last pre-norm residual, just like the other block outputs."""
        tokens, pos, mask = batch(paths, self.device)
        if cache is not None:
            cache = fork(cache, len(tokens), mask.shape[1] - tokens.shape[1])
        context = nullcontext()
        if attribution:
            from .gegenereignis_llama import capture, attribute

            context = capture(self.model)
        last = []
        hook = self.norm.register_forward_pre_hook(lambda mod, args: last.append(args[0]))
        try:
            with context as first:
                result = self.body(input_ids=tokens, attention_mask=mask, position_ids=pos,
                                   past_key_values=cache, use_cache=True, output_hidden_states=True)
        finally:
            hook.remove()
        hidden = result.hidden_states
        rows = slice(-keep, None) if keep else slice(None)
        states = dict(native=torch.stack([h[:, rows] for h in (*hidden[1:-1], *last)], dim=2))
        if self.dense:
            states.update(self.dense(hidden[10][:, rows]))
        top = None
        if attribution:
            top = attribute(self.model, first, result.past_key_values, pos,
                            start=pos.shape[1] - keep if keep else 0, mask=mask)
            states.update(self.groups.activity(top))
        return result.last_hidden_state, result.past_key_values, states, top

    def book(self, hidden, ids, p, z, need=()):
        mass, scores = [], {}
        for i in range(0, len(ids), 256):
            rows = slice(i, i + 256)
            logits = self.head(hidden[rows])
            mass.append(accounts(logits, ids[rows], p[rows], z[rows]))
            for index in need:
                if i <= index < i + len(logits):
                    scores[index] = logits[index - i].float().cpu().numpy()
        return np.concatenate(mass), scores

    @torch.no_grad()
    def document(self, ids, targets, candidates, control=None):
        ids = list(map(int, ids))
        p, z = self.vocab.book(ids)
        options = {t.start: t for t in candidates if t.start < 512 and t.width == 1}
        sites = sorted(options)[-KS[-1]:]
        need = set(sites) | {t.start for t in targets}
        clean, cache, base, top = self.forward([(0, ids, range(len(ids)))],
                                                attribution=self.groups is not None)
        mass, scores = self.book(clean[0, :-1], ids[1:], p[1:], z[1:], [i - 1 for i in need])
        result = dict(accounts=mass.astype(float).mean(0), n_tokens=len(mass))
        paths, specs = [], []
        for target in targets:
            i = target.start
            variants = cells(self.vocab, ids, target, scores[i - 1], p[i] + z[i])
            for whole, split in zip(variants[::2], variants[1::2]):
                if whole == split or self.vocab.raw(whole) != self.vocab.raw(split):
                    raise ValueError("Invalid phantom")
            if control:
                control.word(target, variants)
            specs.append((target, len(paths)))
            paths.extend(branches(ids, target, variants))
        if paths:
            b = self.read_words(paths, cache, base, specs)
            result.update(b)
        if len(sites) == KS[-1] and len(ids) >= 640:
            selected = {i: best(options[i].cuts, scores[i - 1]) for i in sites}
            paths = list(stacks(ids, selected))
            if any(self.vocab.raw(ids[:i] + list(seq)) != self.vocab.raw(ids[:640])
                   for i, seq, _ in paths):
                raise ValueError("Stack changed text")
            if control:
                control.stack(paths)
            result.update(self.read_stack(paths, cache, base, ids, p, z, mass))
        return result, None if top is None else (top[0].cpu().numpy()[:-1], mass)

    def read_words(self, paths, cache, base, specs):
        # Limit KV replication. Only word ends and the next sixteen rows are read.
        parts = []
        for i in range(0, len(paths), 10):
            _, updated, signals, _ = self.forward(paths[i:i + 10], cache, TRAIL + 1, bool(self.groups))
            del updated
            parts.append(signals)
        all_signals = {k: torch.cat([d[k] for d in parts]) for k in parts[0]}
        data = {}
        for target, j in specs:
            kind, i = target.kind, target.start
            for key, values in all_signals.items():
                def save(label, x):
                    data.setdefault(f"B/{kind}/{key}/{label}", []).append(x)

                d = distance
                if kind == "recut":
                    save("form", d(values[j], values[j + 1]))
                    continue
                w, s, r, t, repeat = values[j:j + 5]
                save("form", (d(w, s) + d(r, t)) / 2)
                save("text", (d(w, r) + d(s, t)) / 2)
                save("noise", d(w, repeat))
                if key in base:
                    save("gap", d(w, base[key][0, i:i + TRAIL + 1]))
                if self.dense and key != "native":
                    save("change", self.dense.rate(key, s) - self.dense.rate(key, w))
        return {k: torch.stack(v).cpu().numpy() for k, v in data.items()}

    def read_stack(self, paths, cache, base, ids, p, z, mass):
        hidden, _, signals, _ = self.forward(paths, cache, 128)
        result = {}
        for key, values in signals.items():
            result["C/" + key + "/distance"] = distance(values, values[:1]).mean(1).cpu().numpy()
            result["C/" + key + "/gap"] = distance(values[0], base[key][0, 512:640]).mean(0).cpu().numpy()
            if self.dense and key != "native":
                result["C/" + key + "/rate"] = self.dense.rate(key, values).mean(1).cpu().numpy()
        # Targets 512..639 depend on the preceding row, including the last edited word.
        books = [self.book(x[-129:-1], ids[512:640], p[512:640], z[512:640])[0] for x in hidden]
        result["C/mass"] = np.array(books, dtype=float)[:, :, :4].sum(1)
        result["C/plain"] = mass[511:639, :4].astype(float).sum(0)
        return result


def distance(x, y):
    if x.dtype == torch.bool:
        return (x != y).sum(-1).float()
    return (x.float() - y.float()).square().sum(-1)
