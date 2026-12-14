"""Draw the opening picture of the README: a medical record, sequenced.

On the left, the record as a database holds it: a cloud of codes from four tables. In the middle, the
same codes in order, drawn as a double helix in which every rung is one visit, placed at its date and
colored by the kinds of codes it holds. The helix descends with the patient's kidney function. On the
right, possible futures.

What is real and what is drawn: the codes, the visit dates, the mix of codes in each rung, the kidney
function (eGFR, smoothed) and the three diagnosis dates come from one synthetic Synthea patient, see
prepare_example_patient.py. Diagnoses are shown by their ICD-10 codes, translated from the SNOMED CT
codes that Synthea writes. The positions of the codes in the cloud and the futures are drawn.

Moving lights are a CSS animation, which stops for readers who prefer reduced motion.

Usage: python scripts/figures/record_to_sequence.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "docs/images/record-to-sequence.svg"
P = json.loads((HERE / "example_patient.json").read_text())
W, H = 1200, 600
X0, X1 = 432, 930                                     # January 2016 and "today", the last visit
AMP, PERIOD = 50, 124                                 # radius and pitch of the helix
KINDS = {"diagnosis": ("#ff6b6b", "diagnosis"), "lab": ("#4db5ff", "test or measurement"),
         "procedure": ("#2fd3b0", "procedure"), "medication": ("#ffc94d", "medication")}
rng = np.random.default_rng(11)


def year(iso: str) -> float:
    d = date.fromisoformat(iso)
    return d.year + (d.timetuple().tm_yday - 1) / 365.25


START, END = 2016.0, year(P["visits"][-1]["date"])


def tx(t):
    return X0 + (np.asarray(t) - START) / (END - START) * (X1 - X0)


# ---------------------------------------------------------------- the helix
gt, gv = np.array([year(d) for d, _ in P["egfr"]]), np.array([v for _, v in P["egfr"]])


def kidney(t):
    """eGFR smoothed with a one-year Gaussian window."""
    w = np.exp(-0.5 * ((np.atleast_1d(t)[:, None] - gt) / 1.0) ** 2)
    return (w @ gv) / w.sum(1)


def axis(x):
    t = START + (np.atleast_1d(x) - X0) / (X1 - X0) * (END - START)
    return 205 + (110 - kidney(np.clip(t, START, END))) * 2.45


def strand(x, side):
    phase = 2 * np.pi * (np.atleast_1d(x) - X0) / PERIOD + (0 if side == 0 else np.pi)
    return axis(x) + AMP * np.sin(phase), np.cos(phase)      # height on the page, depth


def path(xs, ys) -> str:
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def halves(front: bool) -> str:
    """The stretches of both strands that lie in front of the axis, or behind it."""
    out = []
    xs = np.arange(X0 - 22, X1 + 0.1, 2.0)
    for side in (0, 1):
        ys, depth = strand(xs, side)
        keep = (depth >= -0.05) if front else (depth <= 0.05)
        run = []
        for k, yes in enumerate(keep):
            if yes:
                run.append(k)
            if run and (not yes or k == len(keep) - 1):
                if len(run) > 1:
                    out.append(path(xs[run], ys[run]))
                run = []
    return " ".join(out)


def rungs() -> list[str]:
    o = []
    for v in P["visits"]:
        x = float(tx(year(v["date"])))
        a, b = sorted(float(strand(x, s)[0][0]) for s in (0, 1))   # diagnoses at the top, medications at the bottom
        kinds = [k for k in KINDS if v["codes"].get(k)]
        share = np.sqrt([v["codes"][k] for k in kinds])         # square root, so a few diagnoses stay visible next to many tests
        cut = np.concatenate([[0], np.cumsum(share) / share.sum()])
        for k, lo, hi in zip(kinds, cut, cut[1:]):
            o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{a + (b - a) * lo:.1f}" y2="{a + (b - a) * hi:.1f}" stroke="{KINDS[k][0]}"/>')
    return o


# ---------------------------------------------------------------- the record: a cloud of codes
def cloud():
    """Place codes without overlap; those that end up closer to the reader are larger and brighter."""
    by_kind = {k: [c for c in P["codes"] if c["type"] == k and len(c["code"]) <= 10] for k in KINDS}
    icd10 = dict.fromkeys(c["icd10"] for c in P["codes"] if "icd10" in c)      # each once, in order of appearance
    by_kind["diagnosis"] = [{"code": c, "type": "diagnosis"} for c in icd10]
    ckd = {"N18.1", "N18.2", "N18.30", "33914-3"}
    picks = []
    for kind, n in (("diagnosis", 20), ("lab", 44), ("medication", 13), ("procedure", 22)):
        must = [c for c in by_kind[kind] if c["code"] in ckd]
        rest = [c for c in by_kind[kind] if c["code"] not in ckd]
        picks += must + [rest[i] for i in rng.permutation(len(rest))[: n - len(must)]]
    placed = []
    order = sorted(rng.permutation(len(picks)), key=lambda i: picks[i]["code"] not in ckd)      # the kidney codes find a place first
    for i in order:
        c, near = picks[i], rng.random() ** 0.8
        front = 0.75 if c["code"] in ckd else 0.4 if c["type"] == "diagnosis" else 0               # codes that readers will look for stay in front
        near = front + (1 - front) * near
        size = 8.5 + 7.5 * near ** 1.6
        w, h = len(c["code"]) * size * 0.62 + 10, size + 7
        for _ in range(2500):
            x, y = rng.uniform(20 + w / 2, 345 - w / 2), rng.uniform(112, 498)
            if all(abs(x - q[1]) > (w + q[3]) / 2 - 1 or abs(y - q[2]) > (h + q[4]) / 2 + 1 for q in placed):
                placed.append((c, x, y, w, h, size, near, rng.uniform(-16, 16)))
                break
    return placed


def chips(placed) -> list[str]:
    o = []
    for c, x, y, w, h, size, near, turn in sorted(placed, key=lambda q: q[6]):
        col = KINDS[c["type"]][0]
        o.append(f'<g transform="translate({x:.1f},{y:.1f}) rotate({turn:.1f})" opacity="{0.38 + 0.62 * near:.2f}">'
                 f'<rect x="{-w / 2:.1f}" y="{-h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{col}" fill-opacity="0.13" stroke="{col}" stroke-opacity="0.65"/>'
                 f'<text class="code" y="{size * 0.35:.1f}" font-size="{size:.1f}" text-anchor="middle" fill="{col}">{c["code"]}</text></g>')
    return o


def threads(placed) -> list[tuple[str, str]]:
    """From each code, a thread that joins one of the two strands where the helix begins."""
    out = []
    ends = [(X0 - 22, float(strand(X0 - 22, s)[0][0])) for s in (0, 1)]
    ends.sort(key=lambda e: e[1])
    mid = np.median([q[2] for q in placed])
    for c, x, y, w, *_ in placed:
        ex, ey = ends[0 if y < mid else 1]
        sx = x + w / 2
        out.append((c["type"], f"M{sx:.1f},{y:.1f} C{sx + (ex - sx) * 0.55:.1f},{y:.1f} {ex - 55:.1f},{ey:.1f} {ex:.1f},{ey:.1f}"))
    return out


# ---------------------------------------------------------------- the futures (drawn)
def futures():
    t = np.linspace(0, 1, 40)
    y0 = float(axis(X1)[0])
    slope = float(axis(X1)[0] - axis(X1 - 12)[0]) / 12 * 215
    out = []
    for s in np.linspace(0, 1, 13):
        y = y0 + slope * 0.5 * t * (1 - t) ** 2 + (s ** 1.15 * 172 - 22) * t ** 1.3 + 7 * np.sin(6 * t + 3 * s) * t * (1 - t)
        out.append((s, path(X1 + 215 * t, y), float(y[-1])))
    return y0, out


def label(x, y, s, size=18, anchor="start", weight=600, color="#f1f4ff", extra="") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}" '
            f'stroke="#0a0d20" stroke-width="5" stroke-opacity="0.8" stroke-linejoin="round" paint-order="stroke" {extra}>{s}</text>')


def main() -> None:
    placed = cloud()
    th = threads(placed)
    y0, fan = futures()
    front, back = halves(True), halves(False)
    whole = " ".join(path(xs, strand(xs, s)[0]) for s in (0, 1) for xs in [np.arange(X0 - 22, X1 + 0.1, 3.0)])
    stars = "".join(f'<circle cx="{rng.uniform(0, W):.0f}" cy="{rng.uniform(0, H):.0f}" r="{rng.uniform(0.4, 1.2):.1f}" opacity="{rng.uniform(0.1, 0.45):.2f}"/>' for _ in range(130))
    n = len(P["visits"])

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">',
         '<title id="t">A medical record, sequenced</title>',
         f'<desc id="d">On the left, a cloud of medical codes in four colors: diagnoses, tests, procedures and medications. Threads lead from the codes into a double helix. '
         f'Each rung of the helix is one of {n} visits over ten years, at its date, and the helix descends as kidney function falls through three stages of chronic kidney disease. '
         'At the last visit, marked today, the helix opens into a fan of possible futures.</desc>',
         """<style>
  text { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  .code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight: 600; }
  .lights { stroke-dasharray: 0.1 92; animation: run 6s linear infinite; }
  .beat { animation: beat 3.4s ease-in-out infinite; }
  @keyframes run { from { stroke-dashoffset: 92.1; } to { stroke-dashoffset: 0; } }
  @keyframes beat { 50% { opacity: 0.5; } }
  @media (prefers-reduced-motion: reduce) { .lights, .beat { animation: none; } }
</style>""",
         f'''<defs>
  <clipPath id="frame"><rect width="{W}" height="{H}" rx="16"/></clipPath>
  <linearGradient id="sky" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#070a1a"/><stop offset="0.55" stop-color="#0c1130"/><stop offset="1" stop-color="#1a1440"/></linearGradient>
  <linearGradient id="dna" gradientUnits="userSpaceOnUse" x1="{X0}" y1="0" x2="{X1}" y2="0"><stop offset="0" stop-color="#8fa8ff"/><stop offset="0.6" stop-color="#e3e8ff"/><stop offset="1" stop-color="#ffffff"/></linearGradient>
  <linearGradient id="fan" gradientUnits="userSpaceOnUse" x1="{X1}" y1="0" x2="{X1 + 215}" y2="0"><stop offset="0" stop-color="#ffffff"/><stop offset="0.35" stop-color="#c4b5fd"/><stop offset="1" stop-color="#8b6bff" stop-opacity="0.25"/></linearGradient>
  <radialGradient id="now"><stop offset="0" stop-color="#ffffff" stop-opacity="0.95"/><stop offset="0.25" stop-color="#c4b5fd" stop-opacity="0.55"/><stop offset="1" stop-color="#8b6bff" stop-opacity="0"/></radialGradient>
  <filter id="glow" x="-10%" y="-30%" width="120%" height="160%"><feGaussianBlur stdDeviation="5"/></filter>
</defs>
<g clip-path="url(#frame)">
<rect width="{W}" height="{H}" fill="url(#sky)"/><g fill="#cdd6ff">{stars}</g>''']

    # threads, cloud
    for k, (col, _) in KINDS.items():
        o.append(f'<path d="{" ".join(d for kind, d in th if kind == k)}" fill="none" stroke="{col}" stroke-opacity="0.24" stroke-width="1.1"/>')
    o.append(f'<path class="lights" d="{" ".join(d for _, d in th)}" fill="none" stroke="#ffffff" stroke-opacity="0.85" stroke-width="2.4" stroke-linecap="round"/>')
    o += chips(placed)

    # helix: far strands, rungs, near strands
    o += [f'<g fill="none" stroke="url(#dna)" stroke-linecap="round" stroke-linejoin="round"><path d="{whole}" stroke-width="9" stroke-opacity="0.3" filter="url(#glow)"/>',
          f'<path d="{back}" stroke-width="2.6" stroke-opacity="0.5"/></g>',
          '<g stroke-width="2.3">', *rungs(), "</g>",
          f'<path d="{front}" fill="none" stroke="url(#dna)" stroke-width="4.6" stroke-linecap="round" stroke-linejoin="round"/>',
          f'<path class="lights" d="{whole}" fill="none" stroke="#ffffff" stroke-width="5" stroke-linecap="round"/>']

    # futures
    o += [f'<path d="{" ".join(d for _, d, _ in fan)}" fill="none" stroke="url(#fan)" stroke-width="7" stroke-opacity="0.22" filter="url(#glow)"/>',
          f'<path d="{" ".join(d for _, d, _ in fan)}" fill="none" stroke="url(#fan)" stroke-width="1.8" stroke-dasharray="7 5"/>',
          f'<line x1="{X1}" x2="{X1}" y1="{y0 - 128:.0f}" y2="{H - 96}" stroke="#ffffff" stroke-opacity="0.35" stroke-dasharray="2 5"/>',
          f'<circle class="beat" cx="{X1}" cy="{y0:.1f}" r="46" fill="url(#now)"/><circle cx="{X1}" cy="{y0:.1f}" r="6" fill="#ffffff"/>',
          label(X1, y0 - 138, "today", 16, "middle"),
          label(X1 + 222, fan[0][2] + 5, "steady", 14, weight=500, color="#cfc6ff"), label(X1 + 222, fan[-1][2] + 5, "falling", 14, weight=500, color="#cfc6ff")]

    # kidney-disease diagnoses
    for iso, stage in P["ckd"]:
        x = float(tx(year(iso)))
        y = float(axis(x)[0]) - AMP
        o += [f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y - 30:.1f}" y2="{y - 2:.1f}" stroke="#ff6b6b" stroke-width="1.6"/><circle cx="{x:.1f}" cy="{y - 30:.1f}" r="3.6" fill="#ff6b6b"/>',
              label(x, y - 41, f"{'kidney disease, ' if stage == 1 else ''}stage {stage}", 14, "middle", 600, "#ffb3b3")]

    # what the height means
    nx, ny = X0 + 30, 412
    o += [f'<path d="M{nx - 14},{ny - 14} v34 m-5,-7 l5,8 l5,-8" fill="none" stroke="#a9b4e6" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
          label(nx, ny, "the strand descends", 15, weight=500, color="#c3cdf7"), label(nx, ny + 20, "as kidney function falls", 15, weight=500, color="#c3cdf7")]

    # time axis
    for yr in range(2016, 2027, 2):
        o.append(f'<line x1="{tx(yr):.1f}" x2="{tx(yr):.1f}" y1="{H - 96}" y2="{H - 90}" stroke="#8d98cf"/>' + label(float(tx(yr)), H - 74, yr, 13, "middle", 500, "#a9b4e6"))
    o.append(f'<line x1="{X0}" x2="{X1}" y1="{H - 96}" y2="{H - 96}" stroke="#8d98cf" stroke-opacity="0.7"/>')

    # headings and legend
    for x, head, sub in ((28, "The record", f"{P['rows']:,} coded entries from four tables"), (X0 - 8, "The sequence", f"{n} visits over ten years, in order"), (X1 + 70, "The forecast", "what may come next")):
        o += [label(x, 46, head, 25, weight=700), label(x, 72, sub, 16, weight=450, color="#c3cdf7")]
    x = 28
    for col, name in KINDS.values():
        o.append(f'<rect x="{x}" y="{H - 36}" width="13" height="13" rx="3" fill="{col}"/>' + label(x + 20, H - 25, name, 14.5, weight=500, color="#dbe1ff"))
        x += 42 + len(name) * 7.6
    o += [label(W - 28, H - 25, "one rung = one visit, colored by what it recorded", 14.5, "end", 500, "#dbe1ff"), "</g>", "</svg>\n"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(o))
    print(OUT, f"{OUT.stat().st_size / 1024:.0f} KB; {len(placed)} codes, {n} visits")


if __name__ == "__main__":
    main()
