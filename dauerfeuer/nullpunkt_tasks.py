"""Fixed few-shot probes. No remote data, sampling, chat template or BOS."""

from __future__ import annotations

from base64 import b64encode
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

from .communities_io import canonical

N = 30
MIN_EXACT = 8
WORDS = """apple tree sky sea light night sun moon rain snow
bird horse fish duck bear boat train ship road field
book glass paper music water bread milk coffee tea rice
green blue white black yellow red sweet cold warm tall
spring summer winter autumn morning evening time life school work
friend father mother sister brother child family city house garden""".split()

# Single public words from the Fon UDHR, articles 1–30, ranked as in
# Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI@6f9e080, experiments/svd_tail/
# prompts.py:fongbe_material and data/udhr_fon_eng.json (minimum length here 3).
FON = """tɔn acɛ gbɛtɔ enɛ mɛɖe ɖokpo gbɔn hɛn sɛn gbɛ
yetɔn zɔn alɔ hɛnnu mɛtɔn nukɔn nuɖe azɔ eɖee hwɛ
ɖee byɔ elɔ jijɔn nunɔ nyɔna walɔ ylɔ afɔ akwɛ
akɔta amɔ dandanmɛ dɔn etɔn hwlɛn hwɛnukɔn kplɔn lobɔ mɛkannu
nunɔmɛ nyɔnu sinsɛn togunmɛ tɛn yeɖee ɖebu ɖevo ɖevomɛ akwɛlinu
alɔdo alɔkpa alɔlyɛn alɔnunɔ alɔwlivi axɔsuzɔ ayiɖe azɔgba azɔgbɔjɛ azɔjigbɛ""".split()
FON_ASCII = """kpo sin alo nyi kpodo sixu jlo alinu kpan lee
hwenu enyi sisi togun ayi hun tuto wema blo gba
hwe kan linlin lobo ali bonu cobo cobonu dandan dodo
gan gannu gbe kpaa lin sun tiin van xwedo xwiji
zinzan agban ahizi asi asikuku asu asukuku dokpo eye fifa
ganji ganxuxo gosin hugan huzu hwedo jla kaka kpa kpe""".split()
BRAILLE = str.maketrans("abcdefghijklmnopqrstuvwxyz", "⠁⠃⠉⠙⠑⠋⠛⠓⠊⠚⠅⠇⠍⠝⠕⠏⠟⠗⠎⠞⠥⠧⠺⠭⠽⠵")
RECODE = ("upper", "braille", "hex", "decode", "fon_braille", "fon_hex", "fon_decode")
TASKS = ("copy", "base64_copy", "fon_copy", *RECODE, "switch", "stay")


@dataclass(frozen=True)
class Probe:
    prompt: str
    target: str
    other: str = ""  # first word in the opposite language


def _mapping(task, word):
    code = b64encode(word.encode()).decode()
    return {"copy": (word, word), "upper": (word, word.upper()),
            "braille": (word, word.translate(BRAILLE)), "hex": (word, word.encode().hex()),
            "base64_copy": (code, code), "decode": (code, word)}[task]


def probe(task, i):
    if task in ("switch", "stay"):
        # Identical English sources, only the final language cue changes.
        # Balance the two subject pronouns within each split.
        en, de = ("We", "Wir") if i % 2 else ("I", "Ich")
        prefix = ("English: We like dogs.\nGerman: Wir mögen Hunde.\n"
                  "English: I like cats.\nGerman: Ich mag Katzen.\n"
                  f"English: {en} like the word \"{WORDS[i]}\".\n")
        if task == "switch":
            return Probe(prefix + "German:", " " + de, " " + en)
        return Probe(prefix + "English:", " " + en, " " + de)

    words = FON_ASCII if task == "fon_braille" else FON if task.startswith("fon_") else WORDS
    kind = "base64_copy" if task == "fon_copy" else task.removeprefix("fon_")
    examples = [_mapping(kind, w) for w in ("cat", "dog", "map", "hat")]
    prefix = "".join(f"{src} -> {dst}\n" for src, dst in examples)
    src, dst = _mapping(kind, words[i])
    return Probe(prefix + src + " ->", " " + dst)


def battery(tokenizer):
    """Split by item across tasks. Check BPE boundaries before measuring anything."""
    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    result = {}
    for task in TASKS:
        rows = []
        for i in range(2 * N):
            p = probe(task, i)
            prompt, target, other = map(encode, (p.prompt, p.target, p.other))
            if not prompt or not target or prompt + target != encode(p.prompt + p.target):
                raise ValueError(f"Unstable token boundary: {task} {i}")
            if p.other and (len(target) != 1 or len(other) != 1 or target == other
                            or prompt + other != encode(p.prompt + p.other)):
                raise ValueError("Need distinct single-token alternatives")
            rows.append((prompt, target, other))
        result[task] = rows
    return result


def battery_hash(items):
    return sha256(canonical(items)).hexdigest()


def batches(rows, batch, device):
    """Right padding follows every scored prefix. No padding enters any score."""
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        ids = [torch.tensor(p + y[:-1]) for p, y, _ in part]
        block = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True).to(device)
        targets = torch.zeros_like(block)
        mask = torch.zeros_like(block, dtype=torch.bool)
        for j, (prompt, target, _) in enumerate(part):
            pos = slice(len(prompt) - 1, len(prompt) + len(target) - 1)
            mask[j, pos] = True
            targets[j, pos] = torch.tensor(target, device=device)
        yield block, mask, targets, part


def exact(logits, mask, targets):
    return ((logits.argmax(-1) == targets) | ~mask).all(1)


def gate(hits):
    """No pooling across seeds, no selection of individual test examples."""
    counts = {k: int(np.sum(v)) for k, v in hits.items()}
    if any(len(v) != N for v in hits.values()) or not hits:
        raise ValueError("Incomplete capability screen")
    return dict(hits=counts, n=N, keep=min(counts.values()) >= MIN_EXACT)


@torch.no_grad()
def screen(items, model, device, batch, replacements=None):
    """Run the first N examples only, before any lesion on task prompts."""
    out = {}
    for task, rows in items.items():
        hits = {"native": []}
        for block, mask, targets, _ in batches(rows[:N], batch, device):
            logits = model(input_ids=block, use_cache=False).logits
            hits["native"].extend(exact(logits, mask, targets).tolist())
            if replacements is not None:
                for name, other in replacements(block):
                    hits.setdefault(name, []).extend(exact(other, mask, targets).tolist())
        out[task] = gate(hits)
    return out


# A short, freely generated continuation, scored independently of teacher forcing.
LANGUAGE = {"en": "i we like love the word words is are very good and".split(),
            "de": "ich wir mag mögen liebe lieben das die wort wörter ist sind sehr gut und".split()}
STEPS = 8
LANGUAGE_TASKS = ("switch", "stay")


def classify(text):
    """Require two distinct complete marker words. Abstain on mixed evidence."""
    import re

    # Do not count an unfinished trailing word at the decoding budget.
    words = set(re.findall(r"\b[^\W\d_]+\b(?=\W)", text.lower()))
    en, de = (len(words.intersection(LANGUAGE[k])) for k in ("en", "de"))
    if min(en, de):
        return "mixed"
    return "en" if en >= 2 else "de" if de >= 2 else "unknown"


@torch.no_grad()
def generate(rows, tokenizer, forward, device, batch):
    """Greedy, no answer tokens, no reuse of native prefixes across interventions."""
    labels = []
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        ids = [list(p) for p, _, _ in part]
        for _ in range(STEPS):
            padded = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in ids], batch_first=True)
            logits = forward(padded.to(device))
            idx = [len(x) - 1 for x in ids]
            for x, token in zip(ids, logits[range(len(ids)), idx].argmax(-1).tolist()):
                x.append(token)
            del logits
        for seq, (prompt, _, _) in zip(ids, part):
            answer = seq[len(prompt):]
            if tokenizer.eos_token_id in answer:
                answer = answer[:answer.index(tokenizer.eos_token_id)]
            labels.append(classify(tokenizer.decode(answer, clean_up_tokenization_spaces=False)))
    return np.array(labels)
