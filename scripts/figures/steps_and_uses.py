"""Draw the two explanatory figures of the README.

  from-rows-to-forecast.svg   how rows of codes become a sequence a model can read, in four steps.
                              Real: rows, visits, dates and counts of the synthetic Synthea patient in
                              example_patient.json. Drawn: the risk bars in step 4.
  what-it-is-for.svg          four questions a sequence can answer. Drawings, except the dots of
                              measured kidney function, which are the same patient's.

Both follow the reader's light or dark setting.

Usage: python scripts/figures/steps_and_uses.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parents[1] / "docs/images"
P = json.loads((HERE / "example_patient.json").read_text())
W = 960
KINDS = ("diagnosis", "lab", "procedure", "medication")       # the order VisitGrouper puts them in

STYLE = """
  text { font-family: system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .surface { fill: #ffffff; } .card { fill: #fcfcfb; stroke: #dcdbd6; } .ink { fill: #1f1f1d; } .ink2 { fill: #5a5955; }
  .grid { stroke: #e6e5e0; } .line { stroke: #8f8e88; } .linef { fill: #8f8e88; } .soft { fill: #f1f0ec; } .curve { stroke: #3b3a37; } .dot { fill: #8f8e88; }
  .diagnosis { fill: #ec4647; } .lab { fill: #257de0; } .medication { fill: #f2a600; } .procedure { fill: #00b894; }
  .gen { fill: #6366f1; } .gens { stroke: #6366f1; } .gent { fill: #4338ca; } .genbg { fill: #eef2ff; stroke: #6366f1; }
  .alt { fill: #00b894; } .alts { stroke: #00a383; } .altt { fill: #00735c; }
  .onfill { fill: #ffffff; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #121211; } .card { fill: #1a1a19; stroke: #3b3a37; } .ink { fill: #f2f1ed; } .ink2 { fill: #b5b4ae; }
    .grid { stroke: #30302e; } .line { stroke: #85847e; } .linef { fill: #85847e; } .soft { fill: #262624; } .curve { stroke: #dddcd6; } .dot { fill: #85847e; }
    .diagnosis { fill: #e5484d; } .lab { fill: #338ced; } .medication { fill: #d28e05; } .procedure { fill: #00a888; }
    .gen { fill: #818cf8; } .gens { stroke: #818cf8; } .gent { fill: #a5b0ff; } .genbg { fill: #262a4d; stroke: #818cf8; }
    .alt { fill: #00a888; } .alts { stroke: #1cc7a5; } .altt { fill: #4fdcc0; }
    .onfill { fill: #14142a; }
  }
"""
o: list[str] = []


def text(x, y, s, cls="ink", size=15, weight=400, anchor="middle"):
    o.append(f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')


def rect(x, y, w, h, cls, rx=0, extra=""):
    o.append(f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" {extra}/>')


def line(x1, y1, x2, y2, cls="line", width=2.0, extra=""):
    o.append(f'<line class="{cls}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke-width="{width}" {extra}/>')


def curve(xs, ys, cls="curve", width=2.5, extra=""):
    o.append(f'<polyline class="{cls}" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))}" fill="none" '
             f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" {extra}/>')


def band(xs, lo, hi, cls, opacity):
    pts = [*zip(xs, lo), *zip(xs[::-1], hi[::-1])]
    o.append(f'<path class="{cls}" d="M{" L".join(f"{x:.1f},{y:.1f}" for x, y in pts)}Z" opacity="{opacity}"/>')


def dot(x, y, cls="dot", r=4.0, extra=""):
    o.append(f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="{r}" {extra}/>')


def heading(x, y, n, s):
    dot(x + 11, y - 5, "gen", 11)
    text(x + 11, y, n, "onfill", 13.5, 700)
    text(x + 31, y, s, "ink", 17, 650, "start")


def save(name, height, label):
    IMAGES.mkdir(parents=True, exist_ok=True)
    (IMAGES / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" role="img" aria-label="{label}">'
                               f'<style>{STYLE}</style>\n<rect class="surface" width="{W}" height="{height}" rx="12"/>\n' + "\n".join(o) + "\n</svg>\n")
    print(IMAGES / name)
    o.clear()


def nice(iso):
    d = date.fromisoformat(iso)
    return f"{d.day} {d:%b}"


def stack(x, base, codes, w=20, scale=2.6):
    """One visit as a column of its four kinds of codes; heights go with the square root of the counts."""
    y = base
    for k in reversed(KINDS):
        if codes.get(k):
            h = scale * np.sqrt(codes[k]) + 2
            rect(x - w / 2, y - h, w, h, k, 2)
            y -= h + 2
    return y


# ---------------------------------------------------------------- figure 2: four steps
VISITS = [v for v in P["visits"] if "2024-10-18" <= v["date"] <= "2025-03-14"]
EGFR = dict(P["egfr"])
# Rows of the three visits shown as cards, in no useful order, as a query would return them. The diagnosis
# is shown by its ICD-10 code; Synthea writes it in SNOMED CT (see prepare_example_patient.py).
ROWS = [("medications", "2025-03-14", "197604", "medication", "Digoxin 0.125 mg"),
        ("observations", "2025-01-10", "33914-3", "lab", "eGFR 80.9"),
        ("conditions", "2025-02-14", "N18.30", "diagnosis", "Kidney disease, stage 3"),
        ("observations", "2025-03-14", "2160-0", "lab", "Creatinine 1.9"),
        ("procedures", "2025-01-10", "171207006", "procedure", "Depression screening"),
        ("observations", "2025-02-14", "33914-3", "lab", "eGFR 54.2"),
        ("medications", "2025-01-10", "310798", "medication", "Hydrochlorothiazide")]


def steps():
    # 1: rows
    rect(20, 20, 452, 268, "card", 10)
    heading(38, 52, 1, "Rows, as the database keeps them")
    for x, s in ((38, "table"), (140, "date"), (220, "code"), (312, "meaning")):
        text(x, 80, s, "ink2", 12, 500, "start")
    for i, (table, day, code, kind, meaning) in enumerate(ROWS):
        y = 101 + 23 * i
        rect(34, y - 15, 424, 20, "soft", 3)
        text(38, y, table, "ink2", 12.5, anchor="start")
        text(140, y, day, "ink2 mono", 11.5, anchor="start")
        rect(220, y - 10, 9, 9, kind, 2)
        text(234, y, code, "ink mono", 11.5, 600, "start")
        text(312, y, meaning, "ink", 12.5, anchor="start")
    text(246, 273, f"… and {P['rows'] - len(ROWS):,} more, in several coding systems", "ink2", 12.5)

    # 2: visits
    rect(488, 20, 452, 268, "card", 10)
    heading(506, 52, 2, "Codes that belong together form a visit")
    for j, iso in enumerate(("2025-01-10", "2025-02-14", "2025-03-14")):
        v = next(v for v in VISITS if v["date"] == iso)
        x = 504 + 142 * j
        rect(x, 68, 134, 190, "soft", 8)
        text(x + 12, 89, nice(iso), "ink", 14.5, 650, "start")
        shown = {"diagnosis": "stage 3" if iso == "2025-02-14" else None, "lab": f"eGFR {EGFR[iso]:.0f}"}
        for i, k in enumerate(KINDS):
            y = 101 + 38 * i
            rect(x + 10, y, 5, 30, k, 2)
            n = v["codes"].get(k, 0)
            name = {"diagnosis": "diagnosis" if n == 1 else "diagnoses", "lab": "tests", "medication": "medications", "procedure": "procedures"}[k]
            text(x + 22, y + (13 if shown.get(k) else 20), f"{n} {name}", "ink", 12.5, anchor="start")
            if shown.get(k):
                text(x + 22, y + 28, shown[k], "ink2", 12, anchor="start")
    text(714, 276, "ordered by kind: diagnoses, tests, procedures, medications", "ink2", 12.5)

    # 3: time
    rect(20, 304, 920, 168, "card", 10)
    heading(38, 336, 3, "Visits take their place in time, gaps included")
    days = [date.fromisoformat(v["date"]).toordinal() for v in VISITS]
    x3 = [70 + (d - days[0]) / (days[-1] - days[0]) * 800 for d in days]
    line(40, 428, 920, 428, "line", 1.5)
    for x, v in zip(x3, VISITS):
        stack(x, 425, v["codes"])
        text(x, 446, nice(v["date"]), "ink2", 12)
    for a, b, da, db in zip(x3, x3[1:], days, days[1:]):
        text((a + b) / 2, 463, f"{db - da} days", "gent", 12, 600)

    # 4: read and forecast
    rect(20, 488, 920, 216, "card", 10)
    heading(38, 520, 4, "The model reads the past and forecasts the next visits")
    xs = [74 + 78 * i for i in range(len(VISITS))]
    base = 652
    for i, (x, v) in enumerate(zip(xs, VISITS)):
        stack(x, base, v["codes"])
        text(x, base + 18, f"visit {i + 1}", "ink2", 12)
    last = xs[-1]
    for i, x in enumerate(xs[:-1]):                              # what the last visit may look at: only what came before
        lift = 14 + 5.5 * (len(xs) - 1 - i)
        o.append(f'<path class="gens" d="M{last:.1f},{588:.1f} C{last - 10:.1f},{588 - lift:.1f} {x + 10:.1f},{588 - lift:.1f} {x:.1f},{588:.1f}" fill="none" stroke-width="{1.2 + i * 0.28:.1f}" opacity="{0.35 + 0.1 * i:.2f}"/>')
    text((xs[0] + last) / 2, 692, "each visit looks back, never ahead", "ink2", 13)
    x0 = last + 42
    line(x0, 540, x0, 672, "line", 1.5, 'stroke-dasharray="3 4"')
    text(x0, 692, "today", "ink", 13, 600)
    for i, (h, name) in enumerate(((22, "next visit"), (37, "2nd"), (55, "3rd"))):
        x = x0 + 78 + 88 * i
        rect(x - 25, base - 84, 50, 84, "genbg", 5, 'stroke-width="1.3" stroke-dasharray="4 3"')
        rect(x - 25, base - h, 50, h, "gen", 5, 'opacity="0.85"')
        text(x, base + 18, name, "ink2", 12)
    text(x0 + 166, 692, "chance of the event by then (drawn)", "gent", 13, 600)
    line(x0 + 12, base - 42, x0 + 36, base - 42, width=2.2)
    o.append(f'<path class="linef" d="M{x0 + 42:.1f},{base - 42} l-9,-5 v10 Z"/>')
    save("from-rows-to-forecast.svg", 724, "Four steps. One: rows of codes from several tables, in no useful order. Two: the codes grouped into visits. "
         "Three: seven visits on a time line with 14 to 56 days between them. Four: each visit looks back at earlier ones, and a model forecasts the chance of an event over the next three visits.")


# ---------------------------------------------------------------- figure 3: what it is for
def year(iso):
    d = date.fromisoformat(iso)
    return d.year + (d.timetuple().tm_yday - 1) / 365.25


gt, gv = np.array([year(d) for d, _ in P["egfr"]]), np.array([v for _, v in P["egfr"]])
NOW = gt[-1]


def kidney(t):
    w = np.exp(-0.5 * ((np.atleast_1d(t)[:, None] - gt) / 1.0) ** 2)
    return (w @ gv) / w.sum(1)


def panel(x, y, title, question):
    rect(x, y, 452, 292, "card", 10)
    text(x + 20, y + 32, title, "ink", 18, 650, "start")
    text(x + 20, y + 55, question, "ink2", 14.5, anchor="start")


def today(x, y1, y2):
    line(x, y1, x, y2, "line", 1.4, 'stroke-dasharray="3 4"')
    text(x, y1 - 6, "today", "ink2", 12, 600)


def history(x0, x1, py):
    """The measured kidney function of the example patient, 2020 to today."""
    keep = gt >= 2020
    tx = lambda t: x0 + (np.asarray(t) - 2020) / (NOW - 2020) * (x1 - x0)
    for t, v in zip(gt[keep], gv[keep]):
        dot(float(tx(t)), py(v), "dot", 2.8, 'opacity="0.65"')
    t = np.linspace(2020, NOW, 50)
    curve(tx(t), py(kidney(t)), "curve", 2.6)


def uses():
    # disease progression
    x, y = 20, 20
    panel(x, y, "Disease progression", "How far has it come, and which stage is next?")
    lanes = [("Kidney disease", [("1", 62), ("2", 54), ("3", 46)], [("4", 60), ("5", 46)]),
             ("COPD", [("1", 92), ("2", 70)], [("3", 74)]),
             ("Cancer", [("I", 52), ("II", 110)], [("III", 46), ("IV", 60)])]
    tx0 = x + 134
    now = tx0 + 178
    for r, (name, past, future) in enumerate(lanes):
        yy = y + 102 + 52 * r
        text(x + 20, yy + 20, name, "ink", 14, 550, "start")
        edge = now - sum(w for _, w in past)
        level = 0
        for s, w in past:
            rect(edge + 1, yy, w - 2, 30, "gen", 4, f'opacity="{0.28 + 0.24 * level:.2f}"')
            text(edge + w / 2, yy + 20, s, "ink", 13.5, 650)
            edge, level = edge + w, level + 1
        for s, w in future:
            rect(edge + 2, yy + 1, w - 3, 28, "genbg", 4, 'stroke-width="1.5" stroke-dasharray="4 3"')
            text(edge + w / 2, yy + 20, s, "gent", 13.5, 650)
            edge += w
    today(now, y + 92, y + 252)
    text(now - 12, y + 272, "stages so far", "ink2", 13, anchor="end")
    text(now + 12, y + 272, "expected next", "gent", 13, 600, "start")

    # survival analysis
    x = 488
    panel(x, y, "Survival analysis", "How long until it happens, and for whom is it sooner?")
    ax, ay, aw, ah = x + 58, y + 84, 366, 160
    for f in (0, 0.5, 1):
        line(ax, ay + ah * (1 - f), ax + aw, ay + ah * (1 - f), "grid", 1.2)
        text(ax - 8, ay + ah * (1 - f) + 4, f"{int(100 * f)}%", "ink2", 12, anchor="end")
    rng = np.random.default_rng(4)
    for rate, shape, cls, tcls, name, at in ((0.62, 1.35, "gens", "gent", "lower risk", 2.75), (1.9, 1.25, "curve", "ink", "higher risk", 2.5)):
        t = np.sort(rng.weibull(shape, 46) * 5 / rate)
        gone = rng.uniform(1.2, 8.5, 46)                          # patients who leave the study first
        seen, stop, ev = np.minimum(t, gone), np.minimum(t, gone), t <= gone
        order = np.argsort(stop)
        s, px, pyy, marks = 1.0, [0.0], [1.0], []
        for k, i in enumerate(order):
            if stop[i] > 5:
                break
            if ev[i]:
                px += [stop[i], stop[i]]
                pyy += [s, s * (1 - 1 / (46 - k))]
                s = pyy[-1]
            else:
                marks.append((stop[i], s))
        px.append(5.0), pyy.append(s)
        curve(ax + np.array(px) / 5 * aw, ay + ah * (1 - np.array(pyy)), cls, 2.8)
        for a, b in marks[::2]:
            line(ax + a / 5 * aw, ay + ah * (1 - b) - 5, ax + a / 5 * aw, ay + ah * (1 - b) + 5, cls, 1.6)
        yv = np.interp(at, px, pyy)
        text(ax + at / 5 * aw + 14, ay + ah * (1 - yv) - 12, name, tcls, 14, 600, "start")
    for yr in range(0, 6):
        text(ax + yr / 5 * aw, ay + ah + 19, yr if yr else "now", "ink2", 12)
    text(ax + aw / 2, y + 281, "years · share still free of the event · ticks: left the study early", "ink2", 12.5)

    # forecast for one patient
    x, y = 20, 328
    py = lambda v: y + 238 - np.asarray(v) * 1.02
    for px, title, q in ((20, "Prognostic forecast", "Where is this patient likely to be in three years?"),
                         (488, "Intervention modeling", "What would change if we treated differently?")):
        panel(px, y, title, q)
        ax, now, end = px + 58, px + 272, px + 424
        for v in (0, 50, 100, 150):
            line(ax, float(py(v)), end, float(py(v)), "grid", 1.2)
            text(ax - 8, float(py(v)) + 4, v, "ink2", 12, anchor="end")
        t = np.linspace(0, 1, 30)
        fx = now + (end - now) * t
        start = float(kidney(NOW)[0])
        worse = start * np.exp(-1.15 * t)
        if px == 20:
            for k, a in ((1.0, 0.16), (0.55, 0.22)):
                band(fx, py(worse + k * 34 * t ** 0.8), py(np.maximum(worse - k * 15 * t ** 0.8, 1)), "gen", a)
            curve(fx, py(worse), "gens", 2.8)
            text(end - 2, float(py(62)), "likely range", "gent", 13, 600, "end")
        else:
            better = start * np.exp(-0.28 * t) + 3 * np.sin(np.pi * t)
            for c, cls in ((worse, "gen"), (better, "alt")):
                band(fx, py(c + 9 * t ** 0.8), py(np.maximum(c - 7 * t ** 0.8, 1)), cls, 0.18)
            curve(fx, py(worse), "gens", 2.8)
            curve(fx, py(better), "alts", 2.8)
            text(end - 2, float(py(better[-1])) - 18, "new medication today", "altt", 13, 600, "end")
            text(end - 62, float(py(worse[-1])) + 4, "unchanged", "gent", 13, 600, "end")
            bx = end + 8
            line(bx, float(py(better[-1])), bx, float(py(worse[-1])), "line", 2)
            for v in (better[-1], worse[-1]):
                line(bx - 4, float(py(v)), bx, float(py(v)), "line", 2)
        history(ax, now, py)
        today(now, y + 84, float(py(0)))
        dot(now, float(py(start)), "ink", 4.5)
        for yr in (2020, 2022, 2024):
            text(ax + (yr - 2020) / (NOW - 2020) * (now - ax), y + 257, yr, "ink2", 12)
        text(end, y + 257, "+3 years", "ink2", 12, anchor="end")
        text((ax + end) / 2, y + 281, "kidney function (eGFR) · dots: measured" if px == 20 else "kidney function (eGFR) · the bracket is the effect", "ink2", 12.5)
    save("what-it-is-for.svg", 640, "Four panels. Disease progression: stages so far and expected next for kidney disease, COPD and cancer. Survival analysis: two curves of the share of "
         "patients still free of an event over five years. Prognostic forecast: one patient's kidney function with a widening range for the next three years. Intervention modeling: the same patient with "
         "two futures, treatment unchanged and a new medication started today.")


if __name__ == "__main__":
    steps()
    uses()
