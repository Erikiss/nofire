"""Exploratory semantic probe of the entropy run (docs/entropie.md).

    python -m dauerfeuer.semantik --out OUT [--data-root DATA] [--reps 2000]

Asks which kinds of text carry the part of the KA gap (A1 minus A2) that surprisal and entropy
leave unexplained, and where the dense query neurons of A2 fall silent. Reads offset 0 of
OUT/explorativ/entropie, the evaluation documents and their Pile subsets; no model pass.
The categories below were fixed before any result of this probe was seen. Nothing here enters
the verdict. Writes OUT/explorativ/semantik/bericht.md and summary.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import time

import numpy as np

from .collect import tercile_labels
from .config import load_config
from .data import check_pool, load_tokenizer
from .entropie_script import _token_bytes
from .entropie_stats import draws, interval
from .paths import RunPaths
from .pool import EVAL_DOCS_FILE, MANIFEST_FILE
from .session import data_tag
from .utils import atomic_write_text, log, read_json, sha256_file, write_json

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pythia410m_core.yaml"

# Fixed before looking. LINUX and ERROR follow the themes of the owner's selection (Linux,
# Kubernetes and Docker hits; error detectors); the other kinds are generic. Assumptions.
LINUX = re.compile(rb"(?i)\b(?:linux|ubuntu|debian|centos|fedora|redhat|kernel|systemd|sudo|apt-get|yum|"
                   rb"bash|x86_64|gnu|grub|efi|docker|dockerfile|kubernetes|kubectl|k8s|helm|iptables|"
                   rb"icmp|chmod|chown|daemon)\b|/(?:etc|usr|var|proc|dev|bin|opt)/")
ERROR = re.compile(rb"(?i)\b(?:error|errors|exception|traceback|fail|failed|failure|fatal|panic|errno|"
                   rb"denied|invalid|warning|segfault|unreachable|abort|aborted)\b")
CODE = re.compile(rb"[{};]\s*$|^\s*(?:def |class |import |from \S+ import |return\b|#include|#define|"
                  rb"public |private |static |void |var |let |const |function\b)|==|!=|=>|->|::|&&|\|\|")
LINE_KINDS = {"code": CODE, "fehler": ERROR, "linux": LINUX}
# Added after reading the wheel of window 0, so they are tested on window 1024 (disjoint text).
POST_HOC = ("wortinneres", "wiederholung")
# Round 2, fixed before its first result: letters read as codes, after the owner's suggestion
# (genetic code, amino acids, abbreviations). Thresholds are assumptions.
GENCODE = re.compile(rb"(?<![A-Za-z])(?:[ACGTU]{10,}|[acgtu]{10,})(?![A-Za-z])")
AMINO = re.compile(rb"(?<![A-Za-z])[ACDEFGHIKLMNPQRSTVWY]{15,}(?![A-Za-z])")
ABBREV = re.compile(rb"(?<![A-Za-z0-9])[A-Z]{2,6}[0-9]{0,2}(?![A-Za-z0-9])")
CODES = ("gencode", "aminosaeure", "abkuerzung", "einzelbuchstabe")
ROUND1 = ("code", "fehler", "linux", "zahl", "nicht_ascii", "leer", "satzzeichen")
TOKEN_KINDS = (*ROUND1, *POST_HOC, *CODES)
ALPHABET = b"abcdefghijklmnopqrstuvwxyz"
DOC_MIN = 3  # keyword matches that make a document Linux- or error-themed (assumption)
TOP = 20


def not_dna(m):
    """Keep the original round-2 exclusion shared by both exploratory probes."""
    return bool(set(m.group()) - set(b"ACGTUN"))


def token_kinds(pieces: dict[int, bytes], row: np.ndarray):
    """Flags [kind][token] for one window, its document themes, its bytes and token offsets."""
    parts = [pieces[int(i)] for i in row]
    starts = np.cumsum([0] + [len(p) for p in parts])
    raw = b"".join(parts)
    line_starts = np.array([0] + [m.end() for m in re.finditer(rb"\n", raw)])
    bounds = [*line_starts[1:], len(raw)]
    lines = [raw[a:b].rstrip(b"\n") for a, b in zip(line_starts, bounds)]
    line = np.searchsorted(line_starts, starts[:-1], side="right") - 1
    flags = {k: np.array([bool(p.search(s)) for s in lines])[line] for k, p in LINE_KINDS.items()}
    for kind, test in (("zahl", lambda p: any(48 <= c <= 57 for c in p)),
                       ("nicht_ascii", lambda p: any(c >= 0x80 for c in p)),
                       ("leer", lambda p: not p.strip()),
                       ("satzzeichen", lambda p: bool(p.strip()) and max(p) < 0x80
                        and not any(chr(c).isalnum() for c in p))):
        flags[kind] = np.array([bool(p) and test(p) for p in parts])
    letter = lambda c: 65 <= c <= 90 or 97 <= c <= 122
    flags["wortinneres"] = np.array([i > 0 and bool(p) and bool(parts[i - 1]) and letter(p[0])
                                      and letter(parts[i - 1][-1]) for i, p in enumerate(parts)])
    seen, repeat = set(), np.zeros(len(parts), dtype=bool)
    for i in range(1, len(parts)):  # the token pair (t-1, t) occurred earlier in the window
        pair = (int(row[i - 1]), int(row[i]))
        repeat[i] = pair in seen
        seen.add(pair)
    flags["wiederholung"] = repeat
    flags["einzelbuchstabe"] = np.array([len(p.strip()) == 1 and letter(p.strip()[0]) for p in parts])
    for kind, pattern, keep in (("gencode", GENCODE, None), ("aminosaeure", AMINO, not_dna),
                                ("abkuerzung", ABBREV, None)):
        flags[kind] = _spans(raw, starts, pattern, keep)
    empty = np.array([not p for p in parts])  # special tokens carry no text
    for k in (*LINE_KINDS, "gencode", "aminosaeure", "abkuerzung"):
        flags[k] &= ~empty
    themes = {"linux": len(LINUX.findall(raw)) >= DOC_MIN, "fehler": len(ERROR.findall(raw)) >= DOC_MIN}
    return flags, themes, raw, starts


def _spans(raw, starts, pattern, keep=None):
    """Tokens whose bytes overlap a match of pattern."""
    mask = np.zeros(len(starts) - 1, dtype=bool)
    for m in pattern.finditer(raw):
        if keep is None or keep(m):
            mask[np.searchsorted(starts, m.start(), "right") - 1:np.searchsorted(starts, m.end(), "left")] = True
    return mask


def letter_counts(pieces: dict[int, bytes], ids: np.ndarray) -> np.ndarray:
    """Count of each letter a-z in every token, case folded: [..., 26]."""
    lut = np.zeros((int(ids.max()) + 1, len(ALPHABET)))
    for i, p in pieces.items():
        if i < len(lut):
            lut[i] = [p.lower().count(c) for c in ALPHABET]
    return lut[ids]


def _cells(n_docs: int, length: int, edges) -> np.ndarray:
    strata = np.searchsorted(np.asarray(edges), np.arange(length), side="right")
    return np.arange(n_docs)[:, None] * (len(edges) + 1) + strata[None, :]


def _center(a, cells, valid):
    """Remove each document x position cell's mean over valid tokens; zero elsewhere."""
    flat, c, v = np.asarray(a, dtype=np.float64).ravel(), cells.ravel(), valid.ravel()
    size = cells.max() + 1
    n = np.bincount(c[v], minlength=size)
    s = np.bincount(c[v], weights=flat[v], minlength=size)
    mean = np.divide(s, n, out=np.zeros(size), where=n > 0)
    return np.where(v, flat - mean[c], 0.0).reshape(a.shape), mean[c].reshape(a.shape)


def _solve(a, b):
    """Rows of a @ beta = b; a singular row gives NaN, never a pseudo-inverse."""
    beta = np.full(b.shape, np.nan)
    good = np.linalg.matrix_rank(a) == a.shape[-1]
    beta[good] = np.linalg.solve(a[good], b[good][..., None])[..., 0]
    return beta


class Fit:
    """Within-cell least squares of y on the columns of xs, resampled through document weights."""

    def __init__(self, y, xs, cells, valid, weights):
        self.y, self.valid, self.w = np.asarray(y, dtype=np.float64), valid, weights
        self.yc, self.ycell = _center(self.y, cells, valid)
        self.x = np.stack([_center(x, cells, valid)[0] for x in xs], axis=-1)
        keep = (self.x ** 2).sum((0, 1)) > 0  # a kind absent from every cell has no slope
        self.x, self.keep = self.x[..., keep], keep
        a = np.einsum("rd,dkl->rkl", weights, np.einsum("dtk,dtl->dkl", self.x, self.x))
        self.beta = _solve(a, weights @ np.einsum("dtk,dt->dk", self.x, self.yc))

    def residual(self):
        """Observed residual per token (row 0 of the weights)."""
        return np.where(self.valid, self.yc - self.x @ self.beta[0], np.nan)

    def mask_mean(self, mask, residual=True):
        m = mask & self.valid
        n = self.w @ m.sum(1)
        if not residual:
            return np.divide(self.w @ (m * self.y).sum(1), n, out=np.full(len(n), np.nan), where=n > 0)
        num = self.w @ (m * self.yc).sum(1) - np.einsum("rk,rk->r", self.beta,
                                                         self.w @ np.einsum("dt,dtk->dk", m, self.x))
        return np.divide(num, n, out=np.full(len(n), np.nan), where=n > 0)

    def split(self, labels, groups=None):
        """Upper minus lower S tercile, as entropie_stats._tercile_parts, plus the composition of
        document x position cells (optionally by document group) and the within-cell rest."""
        top, bot = (labels == 2) & self.valid, (labels == 0) & self.valid
        w, mean = self.w, self.y[self.valid].mean()
        nt, nb = w @ top.sum(1), w @ bot.sum(1)
        obs = w @ (top * self.y).sum(1) / nt - w @ (bot * self.y).sum(1) / nb
        ct, cb = (top * (self.ycell - mean)).sum(1), (bot * (self.ycell - mean)).sum(1)
        comp = w @ ct / nt - w @ cb / nb
        dx = (w @ np.einsum("dt,dtk->dk", top, self.x)) / nt[:, None] \
            - (w @ np.einsum("dt,dtk->dk", bot, self.x)) / nb[:, None]
        contrib = self.beta * dx
        rest = obs - contrib.sum(1)
        out = dict(obs=obs, contrib=contrib, rest=rest, comp=comp, within=rest - comp)
        if groups:
            out["comp_by"] = {g: w @ (d * ct) / nt - w @ (d * cb) / nb for g, d in groups.items()}
        return out


def _iv(a):
    return interval(np.asarray(a, dtype=np.float64))


def analyze_seed(gap_content, gap_all, dense_q, native, kinds, groups, edges, weights, letters=None):
    """All numbers for one seed. kinds: token masks [D, T]; groups: document masks [D]."""
    valid = np.isfinite(native["surprisal"]) & np.isfinite(native["prior_h"])
    valid[:, 0] = False
    cells = _cells(*valid.shape, edges)
    labels, tercile_edges = tercile_labels(np.where(valid, native["surprisal"], np.nan))
    base = [native["surprisal"], native["prior_h"]]
    structural = base + [native["h"]]
    dummies = [kinds[k] for k in (*ROUND1, *POST_HOC)]
    pre, post, codes = ([kinds[k] for k in group] for group in (ROUND1, POST_HOC, CODES))
    out = dict(tercile_edges=tercile_edges, outcomes={}, residual={})
    for name, y in (("gap_inhalt", gap_content), ("gap_alle", gap_all), ("dicht_q", dense_q)):
        models = {"basis": base, "mit_H": structural, "mit_Kategorien": base + dummies,
                  "mit_beidem": structural + dummies, "mit_H_vorab": structural + pre,
                  "mit_H_neu": structural + post, "mit_H_codes": structural + codes}
        if letters is not None:
            models["mit_H_buchstaben"] = structural + [letters[..., j] for j in range(letters.shape[-1])]
        fits = {m: Fit(y, xs, cells, valid, weights) for m, xs in models.items()}
        splits = {m: f.split(labels, groups if m == "basis" else None) for m, f in fits.items()}
        b = splits["basis"]
        rec = dict(obs=_iv(b["obs"]), via_S=_iv(b["contrib"][:, 0]), via_H=_iv(b["contrib"][:, 1]),
                   rest=_iv(b["rest"]), comp=_iv(b["comp"]), within=_iv(b["within"]),
                   comp_by={g: _iv(v) for g, v in b.get("comp_by", {}).items()},
                   rest_by_model={m: _iv(s["rest"]) for m, s in splits.items()},
                   kinds_part={m: _iv(s["contrib"][:, len(models[m]) - len(dummies):].sum(1))
                               for m, s in splits.items() if m in ("mit_Kategorien", "mit_beidem")
                               and fits[m].keep[-len(dummies):].all()},
                   by_kind={}, by_group={})
        if letters is not None:
            f = fits["mit_H_buchstaben"]
            full = np.full(len(models["mit_H_buchstaben"]), np.nan)
            full[f.keep] = f.beta[0]
            rec["buchstaben"] = full[len(structural):].tolist()
        fit = fits["mit_H"]
        for k in TOKEN_KINDS:
            m = kinds[k] & valid
            rec["by_kind"][k] = dict(tokens=int(m.sum()), docs=int(m.any(1).sum()),
                                     mean=_iv(fit.mask_mean(kinds[k], residual=False)),
                                     residual=_iv(fit.mask_mean(kinds[k])))
        rec["by_kind"]["alle"] = dict(tokens=int(valid.sum()), docs=int(valid.any(1).sum()),
                                      mean=_iv(fit.mask_mean(np.ones_like(valid), residual=False)),
                                      residual=None)
        for g, d in groups.items():
            rec["by_group"][g] = dict(docs=int(d.sum()),
                                      mean=_iv(fit.mask_mean(np.broadcast_to(d[:, None], valid.shape),
                                                             residual=False)))
        out["outcomes"][name] = rec
        out["residual"][name] = fit.residual()
    return out


def _fmt(x):
    return "–" if x is None or not np.isfinite(x) else f"{x:.3g}".replace(".", ",")


def _ci(e):
    return "–" if not e else f"{_fmt(e['value'])} [{_fmt(e['lo'])}; {_fmt(e['hi'])}]"


def _seeds(recs, get):
    """Seed 0 with its interval, the other seeds as values."""
    vals = [get(r) for r in recs]
    return " · ".join([_ci(vals[0]), *(_fmt(v["value"]) if v else "–" for v in vals[1:])])


def _context(raw, starts, i, left=70, right=25):
    a, b = int(starts[i]), int(starts[i + 1])

    def clean(s):
        text = s.decode("utf-8", "replace").replace("\n", "⏎").replace("\t", "⇥")
        return "".join(c if c.isprintable() else "·" for c in text).replace("|", "¦").replace("`", "'")
    return f"{clean(raw[max(0, a - left):a])}⟦{clean(raw[a:b])}⟧{clean(raw[b:b + right])}"


LABELS = {"code": "Codezeile", "fehler": "Zeile mit Fehlerwort", "linux": "Zeile mit Linux/Docker/K8s",
          "zahl": "Token mit Ziffer", "nicht_ascii": "Token mit Nicht-ASCII-Byte",
          "leer": "nur Leerraum", "satzzeichen": "nur Satzzeichen", "alle": "alle Tokens",
          "wortinneres": "Wortinneres (post hoc)", "wiederholung": "wiederholtes Tokenpaar (post hoc)",
          "gencode": "Basenfolge, ≥ 10 aus A/C/G/T/U (Runde 2)",
          "aminosaeure": "Aminosäurefolge, ≥ 15 Großbuchstaben (Runde 2)",
          "abkuerzung": "Abkürzung, 2–6 Großbuchstaben (Runde 2)",
          "einzelbuchstabe": "Token aus einem Buchstaben (Runde 2)"}
OUTCOMES = {"gap_inhalt": "KA-Lücke, inhaltliche Heads", "gap_alle": "KA-Lücke, alle Heads",
            "dicht_q": "A2: feuernde dichte Query-Neuronen (%)"}


def render(res) -> str:
    seeds = list(res["seeds"])
    recs = {o: [res["seeds"][s]["outcomes"][o] for s in seeds] for o in OUTCOMES}
    L = [f"# Semantische Probe · explorativ · Fenster {res['offset']}", "",
         "Die Kategorien „Wortinneres“ und „wiederholtes Tokenpaar“ kamen erst nach dem Lesen des "
         "Glücksrads von Fenster 0 hinzu; geprüft werden sie an Fenster 1024, dessen Text sich mit "
         "Fenster 0 nicht überschneidet. Die Buchstabencodes (Abschnitt 5) kamen in einer zweiten Runde "
         "hinzu und standen vor ihrem ersten Ergebnis fest.", "",
         "Diese Probe hat keinen Einfluss auf das Urteil. Sie liest ein Fenster der Entropie-Auswertung "
         "(`docs/entropie.md`) und rechnet kein Modell. Die Kategorien standen vor dem ersten Ergebnis fest: "
         "Linux/Docker/Kubernetes und Fehlerwörter nach den Themen der Auswahl des Auftraggebers, dazu Code, "
         "Ziffern, Nicht-ASCII, Leerraum und Satzzeichen; je Dokument die Pile-Teilmenge aus dem Manifest. "
         f"Ein Dokument zählt als Linux- oder Fehler-Dokument ab {DOC_MIN} Treffern im Fenster (Annahme). "
         "Zeilenkategorien gelten für jedes Token, das in der Zeile beginnt.", "",
         f"Je Zelle: Seed {seeds[0]} mit 95-%-Intervall aus {res['reps']} Ziehungen ganzer Dokumente, "
         f"danach die Seeds {', '.join(seeds[1:])}. Keine Korrektur für Mehrfachvergleiche. "
         "„Residuum“ ist der Rest innerhalb von Dokument und Positionsbereich nach S, H(t−1) und H(t).", "",
         "## 1. Das ungeklärte Viertel", "",
         "Zerlegt wird der Unterschied zwischen oberem und unterem Surprisal-Terzil wie in der "
         "Entropie-Auswertung (Abschnitt 4). Der Rest teilt sich in die Zusammensetzung (aus welchen "
         "Dokumenten und Positionsbereichen die überraschenden Tokens stammen) und einen Rest innerhalb.", ""]
    for o in ("gap_inhalt", "gap_alle"):
        r = recs[o]
        L += [f"**{OUTCOMES[o]}**", "", "| Größe | Wert |", "|---|---|"]
        for label, get in (("Oben − unten", lambda x: x["obs"]), ("über S", lambda x: x["via_S"]),
                           ("über H(t−1)", lambda x: x["via_H"]), ("Rest", lambda x: x["rest"]),
                           ("davon Zusammensetzung", lambda x: x["comp"]),
                           ("davon innerhalb", lambda x: x["within"]),
                           ("Rest, Modell mit H(t)", lambda x: x["rest_by_model"]["mit_H"]),
                           ("Rest, Modell mit H(t) und den vorab festgelegten Kategorien",
                            lambda x: x["rest_by_model"]["mit_H_vorab"]),
                           ("Rest, Modell mit H(t) und den zwei neuen Kategorien",
                            lambda x: x["rest_by_model"]["mit_H_neu"]),
                           ("Rest, Modell mit H(t) und den Buchstabencodes (Runde 2)",
                            lambda x: x["rest_by_model"].get("mit_H_codes")),
                           ("Rest, Modell mit H(t) und der Buchstabentafel (26 Buchstaben)",
                            lambda x: x["rest_by_model"].get("mit_H_buchstaben")),
                           ("Rest, Modell mit Kategorien", lambda x: x["rest_by_model"]["mit_Kategorien"]),
                           ("Rest, Modell mit beidem", lambda x: x["rest_by_model"]["mit_beidem"]),
                           ("Beitrag der Kategorien (mit beidem)", lambda x: x["kinds_part"].get("mit_beidem"))):
            L.append(f"| {label} | {_seeds(r, get)} |")
        L.append("")
    L += ["## 2. Tokenkategorien", "",
          "Mittelwert der Größe und Residuum je Kategorie (Kategorien überlappen).", ""]
    for o in OUTCOMES:
        r = recs[o]
        L += [f"**{OUTCOMES[o]}**", "", "| Kategorie | Tokens | Dokumente | Mittel | Residuum |", "|---|---|---|---|---|"]
        for k in (*TOKEN_KINDS, "alle"):
            first = r[0]["by_kind"][k]
            L.append(f"| {LABELS[k]} | {first['tokens']} | {first['docs']} | "
                     f"{_seeds(r, lambda x: x['by_kind'][k]['mean'])} | "
                     f"{_seeds(r, lambda x: x['by_kind'][k]['residual']) if k != 'alle' else '–'} |")
        L.append("")
    L += ["## 3. Dokumente", "",
          "Mittel je Dokumentgruppe und Beitrag der Gruppe zur Zusammensetzung (Abschnitt 1).", "",
          "| Gruppe | Dokumente | KA-Lücke inhaltlich | Beitrag zur Zusammensetzung | dichte Query (%) |",
          "|---|---|---|---|---|"]
    for g in res["seeds"][seeds[0]]["outcomes"]["gap_inhalt"]["by_group"]:
        n = recs["gap_inhalt"][0]["by_group"][g]["docs"]
        L.append(f"| {g} | {n} | {_seeds(recs['gap_inhalt'], lambda x: x['by_group'][g]['mean'])} | "
                 f"{_seeds(recs['gap_inhalt'], lambda x: x['comp_by'][g])} | "
                 f"{_seeds(recs['dicht_q'], lambda x: x['by_group'][g]['mean'])} |")
    L += ["", "## 4. Glücksrad", "",
          "Tokens mit dem größten Residuum, gemittelt über die Seeds; ⟦…⟧ markiert das gelesene Token "
          "(die Query). Zum Lesen, nicht zum Zählen.", ""]
    for key, title in (("gap_plus", "KA-Lücke (inhaltlich) weit über der Erwartung: A2 hier viel besser als A1"),
                       ("gap_minus", "KA-Lücke (inhaltlich) weit unter der Erwartung: A2 hier viel schlechter"),
                       ("dicht_minus", "Dichte Query-Neuronen von A2 schweigen weit mehr als erwartet")):
        L += [f"**{title}**", "", "| Residuum | Teilmenge | Kontext |", "|---|---|---|"]
        L += [f"| {_fmt(e['residual'])} | {e['subset']} | {e['context']} |" for e in res["wheel"][key]]
        L.append("")
    L += ["## 5. Buchstaben (Runde 2)", "",
          "Fest vor dem ersten Ergebnis dieser Runde: Basenfolgen (mindestens 10 aus A, C, G, T, U in einer "
          "Schreibweise), Aminosäurefolgen (mindestens 15 Großbuchstaben aus den 20 Einbuchstaben-Codes, nicht "
          "nur Basen), Abkürzungen (2–6 Großbuchstaben, bis zu zwei Ziffern) und Tokens aus einem einzigen "
          "Buchstaben. Die Buchstabentafel gibt jedem Buchstaben a–z ein Gewicht je Vorkommen im Token, "
          "ohne Groß- und Kleinschreibung, nach S, H(t−1) und H(t). Schwellen und Tafel sind Annahmen.", ""]
    for kind in CODES:
        L += [f"**Beispiele: {LABELS[kind]}**", ""]
        L += [f"- {e['subset']}: {e['context']}" for e in res.get("beispiele", {}).get(kind, [])] or ["- keine"]
        L.append("")
    for o in ("gap_inhalt", "dicht_q"):
        w = [r.get("buchstaben") for r in recs[o]]
        if all(w):
            mean = np.nanmean(np.array(w, dtype=float), axis=0)
            order = [j for j in np.argsort(mean) if np.isfinite(mean[j])]
            show = lambda idx: ", ".join(f"{chr(ALPHABET[j])} {_fmt(mean[j])}" for j in idx)
            L += [f"**Buchstabentafel, {OUTCOMES[o]}** (Mittel der Seeds)", "",
                  f"- höchste: {show(order[::-1][:6])}", f"- niedrigste: {show(order[:6])}", ""]
    return "\n".join(L) + "\n"


def _pool(cfg, paths, data_root):
    if data_root is None:
        root = paths.data_root
        if not (root / data_tag(cfg) / MANIFEST_FILE).exists():
            root = paths.out_root / "pools_ohne_training"
    else:
        root = Path(data_root)
    pool = root if (root / MANIFEST_FILE).exists() else root / data_tag(cfg)
    check_pool(cfg, pool)
    return pool


def run(cfg, out, data_root=None, reps=2000, offset=0):
    start = time.monotonic()
    paths = RunPaths.make(out, cfg.name)
    src, dest = paths.out_root / "explorativ" / "entropie", paths.out_root / "explorativ" / "semantik"
    if offset:
        dest = dest / f"offset{offset}"
    summary = read_json(src / "summary.json")
    pool = _pool(cfg, paths, data_root)
    digest = sha256_file(pool / EVAL_DOCS_FILE)
    if not summary.get("exploratory") or summary["eval_docs_sha256"] != digest or offset not in summary["offsets"]:
        raise ValueError("The entropy run does not match these evaluation documents")
    manifest = read_json(pool / MANIFEST_FILE)
    length = summary["length"]
    ids = np.load(pool / EVAL_DOCS_FILE, allow_pickle=False)[:, offset:offset + length]
    subsets = [m.get("subset") or "?" for m in manifest["eval_doc_meta"]]
    if len(subsets) != len(ids):
        raise ValueError("Manifest and documents disagree")
    pieces = _token_bytes(load_tokenizer(cfg.model.name, cfg.model.revision), ids)
    per_doc = [token_kinds(pieces, row) for row in ids]
    kinds = {k: np.stack([p[0][k] for p in per_doc]) for k in TOKEN_KINDS}
    letters = letter_counts(pieces, ids)
    groups = {f"Pile: {s}": np.array([x == s for x in subsets]) for s in sorted(set(subsets))}
    groups = {g: d for g, d in groups.items() if d.sum() >= 3}
    groups.update({f"Thema {t}": np.array([p[1][t] for p in per_doc]) for t in ("linux", "fehler")})
    with np.load(src / f"offset{offset}" / "native.npz", allow_pickle=False) as f:
        native = {k: f[k].astype(np.float64) for k in ("h", "prior_h", "surprisal")}
    classes = np.asarray(summary["head_classes"])
    content = np.flatnonzero(classes == "content")
    weights = draws(len(ids), reps, summary["bootstrap_seed"])
    res = dict(exploratory=True, offset=offset, reps=reps, eval_docs_sha256=digest, doc_min=DOC_MIN, seeds={},
               groups={g: int(d.sum()) for g, d in groups.items()},
               subsets={str(s): int(n) for s, n in zip(*np.unique(subsets, return_counts=True))})
    residuals = {}
    for seed in cfg.seeds:
        log(f"Seed {seed}")
        with np.load(src / f"offset{offset}" / f"seed{seed}.npz", allow_pickle=False) as f:
            gap = f["ka_gap"].astype(np.float64)
            count = f["A2_q_dense_count"].astype(np.float64)
        with np.load(src / f"seed{seed}_masks.npz", allow_pickle=False) as f:
            n_dense = f["A2_q"].sum(-1)
        use = np.flatnonzero(n_dense > 0)
        dense_q = 100 * (count[..., use] / n_dense[use]).mean(-1)
        rec = analyze_seed(gap[..., content].mean(-1), gap.mean(-1), dense_q, native, kinds, groups,
                           cfg.eval.early_pos_edges, weights, letters)
        residuals[seed] = rec.pop("residual")
        res["seeds"][str(seed)] = rec
    mean = {o: np.mean([residuals[s][o] for s in residuals], axis=0) for o in ("gap_inhalt", "dicht_q")}
    raws = [p[2] for p in per_doc]
    starts = [p[3] for p in per_doc]

    def pick(a, largest):
        flat = np.where(np.isfinite(a), a, -np.inf if largest else np.inf).ravel()
        order = np.argsort(-flat if largest else flat)[:TOP]
        return [dict(doc=int(d), pos=int(t), residual=float(a[d, t]), subset=subsets[d],
                     context=_context(raws[d], starts[d], t))
                for d, t in (np.unravel_index(i, a.shape) for i in order)]
    res["beispiele"] = {k: [dict(doc=d, subset=subsets[d], context=_context(raws[d], starts[d], int(t[0])))
                            for d, t in ((d, np.flatnonzero(kinds[k][d])) for d in range(len(ids))) if len(t)][:6]
                        for k in CODES}
    res["wheel"] = dict(gap_plus=pick(mean["gap_inhalt"], True), gap_minus=pick(mean["gap_inhalt"], False),
                        dicht_minus=pick(mean["dicht_q"], False))
    res["seconds"] = time.monotonic() - start
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "summary.json", res)
    atomic_write_text(dest / "bericht.md", render(res))
    log(f"Semantic probe written to {dest / 'bericht.md'}")
    return res


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Root of the completed Pythia grid")
    parser.add_argument("--data-root", type=Path, help="Prepared pool root or pool directory")
    parser.add_argument("--reps", type=int, default=2000, help="Document bootstrap replicates")
    parser.add_argument("--offset", type=int, default=0, help="Window of the entropy run")
    args = parser.parse_args(argv)
    if args.reps <= 0:
        parser.error("--reps must be positive")
    run(load_config(CONFIG), **vars(args))


if __name__ == "__main__":
    main()
