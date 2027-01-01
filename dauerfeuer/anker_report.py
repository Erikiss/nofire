"""Render the per-checkpoint and layer tables from verified CPU measurements."""

from __future__ import annotations

import numpy as np

from .anker_cause import interval
from .entstehung_models import CHECKPOINTS
from .utils import atomic_write_text, read_json, sha256_file

LABELS = {"qwen": "Qwen", "70m": "70M", "160m": "160M", "main": "410M Hauptstand",
          "base": "Kausal", "five": "Fünf Neuronen", "mlp": "MLP 5–7", "open": "Zeile 0 offen"}


def fmt(value, places=3):
    if value is None:
        return "–"
    if round(value, places) == 0:
        value = 0.
    return f"{value:.{places}f}".replace(".", ",")


def percent(value):
    return fmt(100*value, 1) if value is not None else "–"


def ci(row, scale=1):
    return "{} [{} bis {}]".format(*(fmt(row[k]*scale, 2 if scale == 100 else 4)
                                  for k in ("value", "lo", "hi")))


def loss_rows(row, raw):
    """Pair lengths within a document. Bootstrap the excess even when no ratio is defined."""
    label = LABELS.get(row["key"], str(row["key"]))
    count = len(raw)
    rng = np.random.default_rng(0)
    weights = np.vstack([np.ones(count), rng.multinomial(count, np.full(count, 1/count), 2000)]) / count
    groups = [(str(t), raw[:, j]) for j, t in enumerate(row["lengths"])]
    if len(groups) > 1:
        groups.append(("pooled", raw.mean(1)))
    for key, samples in groups:
        loss = row["losses"][key]
        excess = weights @ (samples[:, 1] - samples[:, 0])
        name = "Mittel" if key == "pooled" else key
        values = [label, name, *(fmt(loss[k]) for k in ("causal", "full", "isolated", "edit")),
                  ci(interval(excess)), percent(loss["isolation_recovery"]), percent(loss["edit_recovery"])]
        yield "| " + " | ".join(values) + " |"


def tables(ledger):
    keys = ("qwen", "70m", "160m", "main", *CHECKPOINTS)
    search, losses = [], []
    first = None
    for key in keys:
        files = [ledger.dest / f"search_{key}.{ext}" for ext in ("json", "npz")]
        if [sha256_file(p) for p in files] != ledger.get(f"search_{key}")[0]["sha256"]:
            raise ValueError(f"Changed measurement {key}")
        row = read_json(files[0])
        sel = row["selection"]
        jump = sel["jump"]
        layer = str(sel["layer"]) + ("" if sel["threshold_met"] else "*")
        values = [LABELS.get(key, str(key)), str(sel["coordinate"]), str(sel["jump_layer"]), layer,
                  str(sel["neuron"]), fmt(sel["value"]), percent(sel["share"]), fmt(jump["delta"]),
                  fmt(jump["mlp"]), fmt(jump["attention"]), percent(jump["direct_share"]), fmt(100*row["sink"], 2) if "sink" in row else "–"]
        search.append("| " + " | ".join(values) + " |")
        with np.load(files[1], allow_pickle=False) as part:
            losses.extend(loss_rows(row, part["losses"]))
        frac = row["losses"]["256"]["edit_recovery"]
        if key in CHECKPOINTS and first is None and frac is not None and frac >= .5:
            first = key
    path = ledger.dest / "senke.json"
    if sha256_file(path) != ledger.get("senke")[0]["sha256"]:
        raise ValueError("Changed intervention measurements")
    result = read_json(path)
    arms = result["arms"]
    controls = sorted(k for k in arms if k.startswith("control_"))
    answer = (f"Bei Länge 256 erreicht Schritt {first} als erster gemessener Stand mindestens 50 %."
              if first is not None else
              "Bei Länge 256 erreicht kein auswertbarer Stand mindestens 50 % Erholung durch ein Neuron.")
    lines = [
        "## Suche an einzelnen Tokens", "",
        "Alle Indizes beginnen bei 0. s ist die Sprungschicht, L die Eingriffsschicht, d die verfolgte "
        "Koordinate. C gibt den signierten Anteil "
        "am projizierten MLP-Beitrag in L an. Δ ist die Änderung der Koordinate in s. MLP und Attention "
        "ergeben zusammen Δ. Direkt ist der Anteil des einzelnen Neurons an Δ in dieser Schicht. "
        "Liegt L in einer anderen Schicht, ist sein direkter Anteil null. Mittelbare Wirkungen sind dabei offen. "
        "Die Senke der Zeitreihe stammt aus der Entstehungsstudie für Queries ab Position 32.", "",
        "| Stand | d | s | L | Neuron | a* | C (%) | Δ | MLP | Attention | Direkt (%) | Senke (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|", *search,
        "", "## Verlust am Präfixende", "", answer, "",
        "Verluste und Zusatzverlust in Nat. Die Klammern geben das 95-%-Perzentilintervall aus "
        "2 000 Ziehungen ganzer Dokumente an. Die letzten beiden Spalten sind die zurückgeholten "
        "Anteile am mittleren Zusatzverlust. Unter 0,1 Nat steht ein Strich. Für das Mittel bekommen "
        "die drei Längen gleiches Gewicht vor der Division.", "",
        "| Stand | Länge | Kausal | Offen | Isoliert | Neuron | Zusatz | Isolation (%) | Neuron (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|", *losses,
        "", "## Eingriffe an Position 0", "",
        f"**V22 ist {result['V22']}.** Pro Bedingung {result['docs']} Dokumente mit je {result['length']} "
        "Tokens. Senkung bezeichnet 1 minus das Verhältnis der mittleren Gewichte in Schicht 10. "
        "Negative Werte bedeuten Zunahmen. Der Verlust in Nat gilt nur für die Vorhersage nach dem letzten Token.",
        "", "| Eingriff | Senke | Senkung (%) | Senke ab Query 32 | Verlust | Δ Verlust |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("base", "five", "mlp", "open", *controls):
        arm = arms[name]
        label = LABELS.get(name, name.replace("control_", "Kontrolle "))
        values = [label, ci(arm["sink"][10]), ci(arm["reduction_sink"], 100),
                  ci(arm["sink32"][10]), ci(arm["loss"]), ci(arm["loss_change"])]
        lines.append("| " + " | ".join(values) + " |")
    lines += ["", "### Senkengewicht je Schicht", "",
              "Die letzte Spalte zeigt die kleinste und größte mittlere Senke der zehn Kontrollziehungen. "
              "Alle einzelnen Schichtwerte mit Intervallen stehen in `senke.json`.", "",
              "| Schicht | Kausal | Fünf Neuronen | MLP 5–7 | Zeile 0 offen | Kontrollen |",
              "|---:|---:|---:|---:|---:|---:|"]
    for i in range(len(arms["base"]["sink"])):
        def weight(key):
            return arms[key]["sink"][i]["value"]
        control = [weight(k) for k in controls]
        values = [str(i), *(fmt(weight(k), 4) for k in ("base", "five", "mlp", "open")),
                  f"{fmt(min(control), 4)}–{fmt(max(control), 4)}"]
        lines.append("| " + " | ".join(values) + " |")
    if result["dose"]:
        curve = result["dose"]
        lines += ["", "### Dosis", "", "| Faktor | Senke | Kosinus |", "|---:|---:|---:|"]
        for a, sink, cos in zip(curve["doses"], curve["sink"], curve["cosine"]):
            lines.append(f"| {fmt(a, 5)} | {fmt(sink, 5)} | {fmt(cos, 6)} |")
    return "\n".join(lines) + "\n"


def report(ledger):
    path = ledger.dest / "teil1.md"
    atomic_write_text(path, "# Anker · CPU-Messwerte\n\n" + tables(ledger))
    digest = sha256_file(path)
    if not ledger.get("tables") or ledger.get("tables")[-1]["sha256"] != digest:
        ledger.append("tables", sha256=digest)
