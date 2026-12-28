"""Outcome-blind next-token strata for the exploratory lesion profile."""

from __future__ import annotations

import unicodedata

import numpy as np
from scipy.optimize import linear_sum_assignment


# Fixed English surface forms, not contextual part-of-speech annotations.
_CLOSED = """
the a an this that these those each every either neither some any no all both another
he she it we you they me him her us them my his its our your their mine hers ours yours
theirs myself himself herself itself ourselves yourself themselves who whom whose what
which where when why how
is am are was were be been being have has had having do does did doing can could shall
should will would may might must
and or but nor if because although though unless whereas while whether than not
of in to for with on at by from as into about like through over between under against
during before after without within among around across toward towards upon until since
along per despite via beyond throughout beneath behind beside
""".split()
_OPEN = """
time year years day days week weeks month months hour hours minute minutes second seconds
morning night today world country countries city cities state states government law public
people person family friends children women men child woman man mother father parents name
names life lives home house place places room area areas town school schools students student
education university class classes teacher teachers job jobs team group groups company
companies business money price cost costs market economy service services product products
system systems power energy water food health care body heart disease patients patient
treatment study studies research science history art music game games book books story stories
words word language text paper papers article news media information data results result
number numbers value values level levels difference differences order line lines point points
example examples part parts case cases problem problems question questions answer answers
issue issues change changes reason reasons fact facts idea ideas way ways end side sides kind
type types form forms list set page pages site sites computer technology code software source
program programs file files image images model models network process method methods function
functions space figure table test tests report support policy plan development work experience
evidence analysis approach effect effects rate rates relation relationship role size terms
conditions position action actions rights member members population center community society
control attention behavior performance ability event events voice light air land sound hand
hands eyes head mind love hope friend road car cars building face door church field war
decision social political economic national international local federal general small large
big high low old young new good bad great real major important different specific possible
difficult easy clear full free certain strong long short special best common main available
simple natural necessary similar significant recent human popular single regular early late
open red black white blue dark physical personal medical positive negative true false
particular current final normal hard useful interesting successful happy sure close safe
future past private financial professional able likely central total average basic effective
related various whole original take takes taking took taken give gives gave given giving make
made makes making get gets got find found look looks looking see seen saw use uses used using
go going went goes come comes came say says said tell told think thought know knew known feel
felt believe want need help try keep show shows shown called call read write written run
running start started include including provide mean means follow following become bring ask
play put expect understand seem seems appear learn working create provided lead consider based
live spend usually often sometimes always easily clearly quickly actually really probably
especially finally generally
""".split()
_PUNCTUATION = list(".,;:!?")
_FOCUS = ("the", "of", "and")
SETTINGS = {
    "closed": sorted(set(_CLOSED)), "open": sorted(set(_OPEN)), "punctuation": _PUNCTUATION,
    "target": "t+1 in window 0, no first token, inspect next piece only for right boundary",
    "forms": "exact lowercase single token with optional leading space, punctuation separate",
    "max_ratio": 1.10,
    "matching": "one-to-one within contrast, positive within-document overlap, maximize pair "
                "count then minimize sum of max/min ratios of pooled target type frequencies",
    "sampling": "per type pair and document, midpoint ranks down to the smaller count",
}


def _boundary(char):
    # Be conservative about contractions, compounds and partial UTF-8 bytes.
    return (bool(char) and char not in "'’‐‑-\ufffd" and not char.isalnum()
            and unicodedata.category(char) not in ("Mn", "Mc", "Me", "Pc"))


def _occurrences(tokenizer, docs, length):
    pieces = {i: tokenizer.decode([int(i)], clean_up_tokenization_spaces=False)
              for i in np.unique(docs[:, :length + 1])}
    words = set(SETTINGS["closed"] + SETTINGS["open"])
    hits = {}
    for d, row in enumerate(docs[:, :length + 1]):
        tokens = [pieces[i] for i in row]
        for t in range(length - 1):
            token = tokens[t + 1]
            word = token.removeprefix(" ")
            if word not in _PUNCTUATION:
                if word not in words:
                    continue
                if not token.startswith(" ") and not _boundary(tokens[t][-1:]):
                    continue
                if not _boundary(tokens[t + 2][:1]):
                    continue
            hits.setdefault(word, {}).setdefault(d, []).append(t)
    return hits


def _midpoints(positions, size):
    return [positions[(2 * i + 1) * len(positions) // (2 * size)] for i in range(size)]


def _match(hits, counts, forms, left, right):
    targets = sorted(set(forms) & hits.keys())
    controls = sorted(set(SETTINGS["open"]) & hits.keys())
    # A forbidden edge costs more than all admissible edges combined.
    penalty = (len(targets) + 1) * SETTINGS["max_ratio"]
    costs = np.full((len(targets), len(controls)), penalty)
    for i, a in enumerate(targets):
        for j, b in enumerate(controls):
            ratio = max(counts[a], counts[b]) / min(counts[a], counts[b])
            if ratio <= SETTINGS["max_ratio"] and hits[a].keys() & hits[b].keys():
                costs[i, j] = ratio

    pairs = []
    for i, j in zip(*linear_sum_assignment(costs)):
        if costs[i, j] == penalty:
            continue
        a, b = targets[i], controls[j]
        shared = hits[a].keys() & hits[b].keys()
        n = 0
        for d in shared:
            size = min(len(hits[a][d]), len(hits[b][d]))
            left[d, _midpoints(hits[a][d], size)] = True
            right[d, _midpoints(hits[b][d], size)] = True
            n += size
        pairs.append(dict(target=a, control=b, n_target=counts[a], n_control=counts[b],
                          per_side=n, documents=len(shared)))
    return pairs


def build_lexicon(tokenizer, docs: np.ndarray, length: int):
    """Each mask[d,t] describes the observed token at t+1 for KN measured at t."""
    if length < 2 or docs.ndim != 2 or docs.shape[1] != 2 * length:
        raise ValueError("Expected two contiguous token windows of length >= 2")
    hits = _occurrences(tokenizer, docs, length)
    counts = {w: sum(map(len, rows.values())) for w, rows in hits.items()}
    names = (*_FOCUS, "closed", "open", "punctuation", "matched_closed", "matched_open",
             "matched_punctuation", "punct_open")
    masks = {k: np.zeros((len(docs), length - 1), dtype=bool) for k in names}
    for group in ("closed", "open", "punctuation"):
        for word in SETTINGS[group]:
            for d, positions in hits.get(word, {}).items():
                masks[group][d, positions] = True
                if word in _FOCUS:
                    masks[word][d, positions] = True

    pairs = {}
    for group, other in (("closed", "matched_open"), ("punctuation", "punct_open")):
        pairs[group] = _match(hits, counts, SETTINGS[group], masks["matched_" + group], masks[other])
    matched = {p["target"] for p in pairs["closed"]}
    return masks, dict(pairs=pairs, counts={k: int(mask.sum()) for k, mask in masks.items()},
                       type_counts=counts, excluded_focus=[w for w in _FOCUS if w not in matched])
