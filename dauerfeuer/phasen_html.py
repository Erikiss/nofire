"""Self-contained size explorer for the two measured Pythia endpoints."""

from __future__ import annotations

from html import escape
import json
import math
from numbers import Real


def _pairs(curve):
    """Only positive, finite endpoint densities support the log-log model."""
    pairs = []
    for group in ("positional", "content"):
        pair = []
        for side in ("left", "right"):
            endpoint = curve.get(side)
            value = endpoint.get(group) if isinstance(endpoint, dict) else None
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or not 0 < value <= 1):
                return None
            pair.append(float(value))
        pairs.append(pair)
    return pairs


def render(curves: dict) -> str:
    """Render HTML for a local file or a Colab output frame. No network or storage."""
    values, options, missing = [], [], []
    for key, curve in curves.items():
        curve = curve if isinstance(curve, dict) else {}
        label = escape(str(curve.get("label") or key))
        pairs = _pairs(curve)
        if pairs is None:
            missing.append(label)
        else:
            values.append(pairs)
            options.append(f"<option>{label}</option>")
    body = _START
    if values:
        # Labels stay in escaped HTML. Only validated numbers enter the script.
        body += _PANEL.replace("@OPTIONS@", "".join(options))
        body += _SCRIPT.replace("@DATA@", json.dumps(values, allow_nan=False))
    if missing or not values:
        names = " für " + ", ".join(missing) if missing else ""
        body += (f'<p class="warning"><b>Offen{names}.</b> Für eine Kurve brauchen beide Head-Klassen '
                 'bei 410 M und 1,4 B jeweils eine gemessene Dichte über null und höchstens 100 %.</p>')
    return body + "</section></body></html>"


_START = """<!doctype html>
<html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pythia · Position und Inhalt</title>
<style>
.pythia-phasen {
  --ink:#172e42; --muted:#475e70; --line:#d7e3e7; --pos:#00706a; --con:#ae4119;
  max-width:800px; margin:0 auto; background:white; color:var(--ink); color-scheme:light;
  font:15px/1.45 system-ui,sans-serif; font-variant-numeric:tabular-nums;
  border:1px solid var(--line); border-radius:16px; padding:clamp(10px,2.6vw,22px);
  overflow-wrap:anywhere; box-sizing:border-box; container-type:inline-size;
}
.pythia-phasen * { box-sizing:border-box }
.pythia-phasen .kicker { font-weight:700; letter-spacing:.1em; text-transform:uppercase; font-size:12px; color:var(--pos) }
.pythia-phasen h2 { color:var(--ink); margin:4px 0; font-size:clamp(21px,4vw,27px); line-height:1.2 }
.pythia-phasen p { margin:6px 0; font-size:14px; color:var(--muted) }
.pythia-phasen label { display:block; font-weight:600; font-size:14px; margin-top:12px }
.pythia-phasen select { width:100%; background:white; border:1px solid #97aeba; border-radius:8px;
  padding:7px; margin-top:4px; color:inherit; font:16px system-ui,sans-serif }
.pythia-phasen .controls { display:grid; gap:16px; grid-template-columns:1fr 1.3fr }
.pythia-phasen .controls label { min-width:0 }
.pythia-phasen output { float:right; color:var(--pos); font-weight:700 }
.pythia-phasen input { width:100%; margin:0; height:36px; accent-color:var(--pos); cursor:pointer }
.pythia-phasen .presets { display:flex; gap:4px; margin:6px 0 12px }
.pythia-phasen button { flex:1; background:white; border:1px solid var(--line); color:var(--ink);
  border-radius:7px; padding:7px 0; font:600 13px system-ui,sans-serif; cursor:pointer }
.pythia-phasen button[aria-pressed=true] { background:var(--ink); color:white; border-color:var(--ink) }
.pythia-phasen .status { border-radius:6px; padding:6px 10px; font-weight:600; background:#ecf6f5; color:#12564f }
.pythia-phasen .warning { color:#85380b; background:#fff1de; padding:8px 10px; border-radius:6px }
.pythia-phasen .metrics { display:grid; grid-template-columns:repeat(4,1fr); gap:6px; margin:12px 0 0 }
.pythia-phasen .metrics div { background:#f4f7fa; border-radius:8px; padding:8px 10px }
.pythia-phasen .metrics dt { font-size:13px; font-weight:600 }
.pythia-phasen .metrics dd { margin:0; font-size:21px; font-weight:700 }
.pythia-phasen .pos { color:var(--pos) }
.pythia-phasen .con { color:var(--con) }
.pythia-phasen svg { width:100%; display:block; font:12px system-ui,sans-serif; fill:var(--muted) }
.pythia-phasen .legend { display:flex; flex-wrap:wrap; gap:6px 14px; font-size:13px; color:var(--muted) }
.pythia-phasen .legend span { display:flex; align-items:center; gap:5px }
.pythia-phasen .legend i { width:19px; display:inline-block; border-top:2px solid }
.pythia-phasen .legend .dash { border-top-style:dashed }
.pythia-phasen details { border-top:1px solid var(--line); margin-top:12px; padding-top:10px; font-size:14px }
.pythia-phasen summary { cursor:pointer; font-weight:600 }
@container (max-width:520px) {
  .pythia-phasen .controls { grid-template-columns:1fr; gap:0 }
  .pythia-phasen .metrics { grid-template-columns:repeat(2,1fr) }
}
</style></head><body>
<section class="pythia-phasen" lang="de">
<div class="kicker">Pythia · Schicht 10</div>
<h2>Dauerfeuer nach Modellgröße</h2>
<p>Wie viele Query- und Key-Neuronen feuern bei mindestens 20 % der Tokens?
Die Dichte ist ihr Anteil innerhalb der jeweiligen Head-Klasse.</p>
"""

_PANEL = """
<div class="controls">
<label>Rangstrategie<select>@OPTIONS@</select></label>
<label>Parameter <output></output><input type="range" min="410" max="6900" step="1" value="1400"
  aria-label="Parameter in Millionen"></label>
</div>
<div class="presets">
<button type="button" value="410">410 M</button><button type="button" value="1000">1 B</button>
<button type="button" value="1400">1,4 B</button><button type="button" value="2800">2,8 B</button>
<button type="button" value="6900">6,9 B</button>
</div>
<noscript>Für die interaktive Darstellung bitte JavaScript aktivieren.</noscript>
<div aria-live="polite">
<p class="status"></p>
<dl class="metrics">
<div class="pos"><dt>● Position</dt><dd>–</dd></div>
<div class="con"><dt>● Inhalt</dt><dd>–</dd></div>
<div><dt>Inhalt / Position</dt><dd>–</dd></div>
<div><dt>Winkel</dt><dd>–</dd></div>
</dl>
</div>
<svg role="img" aria-label="Dichte nach Modellgröße für positionelle und inhaltliche Heads"></svg>
<div class="legend"><span>● Messung</span><span><i></i>Interpolation</span>
<span><i class="dash"></i>Extrapolation</span></div>
<p>45° bedeutet gleiche Dichten. Über 45° ist die Dichte in den inhaltlichen Heads höher.
Die Zuordnung „inhaltlich“ beruht auf geringer Positionsabhängigkeit. Semantik wird hier indirekt erfasst.</p>
<details><summary>Wie entsteht die Kurve?</summary>
<p>Nur 410 M und 1,4 B sind gemessen. Für jede Klasse verbinden wir die beiden Werte
durch eine Gerade in logarithmischen Koordinaten. Im Diagramm ist die Modellgröße logarithmisch,
die Dichte linear aufgetragen. M steht für Millionen, B für Milliarden Parameter.</p>
<p>D(N) = D(410) × [D(1400) / D(410)]<sup>ln(N/410) / ln(1400/410)</sup>, N in Millionen.
Der Winkel atan2(Inhalt, Position) fasst das Verhältnis in Grad zusammen.
Er belegt weder eine physikalische Rotation noch einen Phasenübergang.
Zwei Messpunkte reichen nicht, um die Form des Verlaufs zu prüfen.</p>
</details>
"""

_SCRIPT = """
<script>
(() => {
  const root = document.currentScript.closest('.pythia-phasen');
  const data = @DATA@;
  const find = selector => root.querySelector(selector);
  const select = find('select'), input = find('input'), chart = find('svg');
  const fields = root.querySelectorAll('dd'), buttons = root.querySelectorAll('button');
  const fmt = (n, places) => n.toLocaleString('de-DE', {maximumFractionDigits:places, minimumFractionDigits:places});
  const anchor = 410, right = 1400, end = 6900, span = Math.log(right / anchor);
  const coord = n => Math.log(n / anchor) / span;
  const limit = coord(end);
  function density([a,b], t) {
    if (t === 0) return a;
    if (t === 1) return b;
    return Math.exp(Math.log(a) + t * (Math.log(b) - Math.log(a)));
  }
  function plot(pairs, t, valid) {
    const width = Math.max(250, chart.clientWidth), left = 46, bottom = 186, top = 20;
    const x = u => left + (width - 24 - left) * u / limit;
    // Stop both series at the first impossible extrapolation.
    const last = Math.max(1, Math.min(limit, ...pairs.map(([a,b]) =>
        b > a ? -Math.log(a) / (Math.log(b) - Math.log(a)) : limit)));
    const peak = Math.min(1, Math.max(...pairs.flatMap(p => [p[0], density(p, last)])));
    const max = Math.min(1, Math.ceil(peak * 100 / 4) * .04);
    const y = d => bottom - (bottom - top) * d / max;
    const label = (x,y,s,align='middle') =>
      '<text x="'+x+'" y="'+y+'" text-anchor="'+align+'">'+s+'</text>';
    let svg = '<rect x="'+x(1)+'" y="'+top+'" width="'+(x(limit)-x(1))+
              '" height="'+(bottom-top)+'" fill="#faf5ee"/>';
    for (let j=0;j<=4;j++) {
      const v = j * max / 4;
      svg += '<path stroke="#dbe5e9" d="M'+left+','+y(v)+' H'+x(limit)+'"/>';
      svg += label(left-6, y(v)+4, fmt(v*100,0)+' %', 'end');
    }
    for (const [n, name] of [[anchor,'410 M'],[right,'1,4 B'],[end,'6,9 B']]) {
      svg += label(x(coord(n)), bottom+20, name);
    }
    svg += '<path stroke="#6b7883" d="M'+x(t)+','+top+' V'+bottom+'"/>';
    for (const [index, pair] of pairs.entries()) {
      const color = index ? 'var(--con)' : 'var(--pos)';
      const point = u => x(u)+','+y(density(pair, u));
      for (const [start, stop, dash] of [[0,1,'none'], [1,last,'5 4']]) {
        const pts = Array.from({length:81}, (_,i) => point(start+(stop-start)*i/80));
        svg += '<polyline fill="none" stroke="'+color+'" stroke-width="2.5" stroke-dasharray="'+
               dash+'" points="'+pts.join(' ')+'"/>';
      }
      for (const u of [0,1]) {
        svg += '<circle fill="'+color+'" cx="'+x(u)+'" cy="'+y(pair[u])+'" r="4.5"/>';
      }
      if (valid) svg += '<circle fill="none" stroke="'+color+'" stroke-width="2" cx="'+
                         x(t)+'" cy="'+y(density(pair,t))+'" r="7"/>';
    }
    chart.setAttribute('viewBox', '0 0 '+width+' 222');
    chart.innerHTML = svg;
  }
  function refresh() {
    const pairs = data[select.selectedIndex], n = Number(input.value), t = coord(n);
    const [p,c] = pairs.map(pair => density(pair, t));
    const valid = p > 0 && p <= 1 && c > 0 && c <= 1;
    const status = find('.status');
    find('output').textContent = fmt(n,0)+' M';
    for (const btn of buttons) btn.setAttribute('aria-pressed', Number(btn.value)===n);
    status.classList.toggle('warning', n > right);
    status.textContent = !valid ? 'Extrapolation offen · Die Kurve verlässt den gültigen Dichtebereich.'
      : n > right ? 'Extrapolation · Ungesicherte Schätzung außerhalb der Messungen'
      : n === anchor || n === right ? 'Messwert · Mittel der Seeds'
      : 'Interpolation · Geschätzter Zwischenwert';
    const text = valid ? [fmt(p*100,2)+' %',fmt(c*100,2)+' %',fmt(c/p,2),fmt(Math.atan2(c,p)*180/Math.PI,1)+'°']
                       : ['–','–','–','–'];
    fields.forEach((field,i) => { field.textContent = text[i]; });
    plot(pairs, t, valid);
  }
  for (const button of buttons) button.onclick = () => { input.value = button.value; refresh(); };
  input.oninput = select.onchange = refresh;
  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(refresh).observe(root);
  refresh();
})();
</script>
"""
