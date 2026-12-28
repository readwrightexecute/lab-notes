#!/usr/bin/env python3
"""Draw the paper's figures (static SVG) from data/*.json.

Bars = median of the runs, whiskers = min-max. Color = drafting mode (blue MTP, orange none), so identity is also in
the row label. Opaque white background so the figures read in GitHub's dark theme too.

usage: python3 scripts/make-figures.py      (from the entry directory)
"""
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent.parent
ROWS = [  # (label, data file, drafting)
    ("Basalt · MTP", "basalt-mtp-1gpu", "mtp"),
    ("Strata · MTP", "strata-mtp-1gpu", "mtp"),
    ("Basalt · none", "basalt-nospec-1gpu", "none"),
    ("Strata · lookup only", "strata-nomtp-1gpu", "none"),
    ("llama.cpp · none", "llamacpp-nommap-1gpu", "none"),
    ("llama.cpp · none, mmap", "llamacpp-1gpu", "none"),
]
COLOR = {"mtp": "#257de0", "none": "#f47230"}
INK, INK2, RULE, AXIS = "#191919", "#666666", "#e7e7e7", "#bdbdbd"


ROWS_PLEIO = [  # §5: Basalt · MTP, where the n-gram table lives
    ("Host, RAM (§2)", "basalt-mtp-1gpu", "mtp"),
    ("Container, RAM", "basalt-mtp-1gpu-pod-ram", "mtp"),
    ("Container, NVMe", "basalt-mtp-1gpu-pod-direct", "mtp"),
]


def series(test, field, rows=ROWS):
    out = []
    for label, f, d in rows:
        t = next(x for x in json.loads((HERE / "data" / f"{f}.json").read_text())["tests"] if x["name"] == test)
        vals = sorted(r[field] for r in t["runs"])
        out.append((label, d, vals[len(vals) // 2], vals[0], vals[-1]))
    return out


def chart(rows, vmax, step, unit, dp, title, out, legend=True):
    L, R, top, row_h, bar_h, W = 175, 640, 52, 44, 16, 700
    H = top + len(rows) * row_h + 44
    x = lambda v: L + v / vmax * (R - L)
    fmt = lambda v: f"{v:,.{dp}f}"
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="20" y="24" font-size="15" font-weight="600" fill="{INK}">{title}</text>']
    lx = 20
    for name, key in (("MTP drafting", "mtp"), ("No MTP drafting", "none")) if legend else ():
        s.append(f'<rect x="{lx}" y="34" width="10" height="10" rx="2" fill="{COLOR[key]}"/>'
                 f'<text x="{lx + 15}" y="43" font-size="12" fill="{INK2}">{name}</text>')
        lx += 130
    t = 0
    while t <= vmax:
        s.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{top + len(rows) * row_h}" '
                 f'stroke="{AXIS if t == 0 else RULE}"/>'
                 f'<text x="{x(t):.1f}" y="{top + len(rows) * row_h + 18}" font-size="12" fill="{INK2}" '
                 f'text-anchor="middle">{t:,}</text>')
        t += step
    s.append(f'<text x="{R}" y="{top + len(rows) * row_h + 36}" font-size="12" fill="{INK2}" text-anchor="end">{unit}</text>')
    for i, (label, d, med, lo, hi) in enumerate(rows):
        cy = top + i * row_h + row_h / 2
        y, w, r = cy - bar_h / 2, x(med) - L, 4
        s.append(f'<text x="{L - 10}" y="{cy + 4.5:.1f}" font-size="13.5" fill="{INK}" text-anchor="end">{label}</text>')
        s.append(f'<path d="M{L},{y:.1f} H{L + w - r:.1f} Q{L + w:.1f},{y:.1f} {L + w:.1f},{y + r:.1f} '
                 f'V{y + bar_h - r:.1f} Q{L + w:.1f},{y + bar_h:.1f} {L + w - r:.1f},{y + bar_h:.1f} H{L} Z" fill="{COLOR[d]}"/>')
        s.append(f'<g stroke="{INK}" stroke-width="1.5" opacity=".75"><line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{cy}" y2="{cy}"/>'
                 f'<line x1="{x(lo):.1f}" x2="{x(lo):.1f}" y1="{cy - 5}" y2="{cy + 5}"/>'
                 f'<line x1="{x(hi):.1f}" x2="{x(hi):.1f}" y1="{cy - 5}" y2="{cy + 5}"/></g>')
        s.append(f'<text x="{max(x(hi), x(med)) + 8:.1f}" y="{cy + 4.5:.1f}" font-size="13" fill="{INK}">{fmt(med)}</text>')
    s.append("</svg>")
    (HERE / "figures" / out).write_text("\n".join(s) + "\n")
    print("wrote figures/" + out)


chart(series("pp512/tg128 prose", "tg_tps"), 180, 20, "decode, tok/s", 1,
      "Decode throughput: ~750-token prompt, 128 tokens, prose", "fig1-decode.svg")
chart(series("pp4096/tg128 prose", "pp_tps"), 4500, 500, "prefill, tok/s", 0,
      "Prefill throughput: ~5,640-token prompt", "fig2-prefill.svg")
chart(series("pp512/tg128 prose", "tg_tps", ROWS_PLEIO), 180, 20, "decode, tok/s", 1,
      "Basalt · MTP decode by n-gram table placement: test (a)", "fig3-ple-io.svg", legend=False)


def series_ram(test, field):  # §6: median of the pass medians, whiskers = lowest and highest pass
    out = []
    for label, f in (("No cap", "uncapped"), ("10 GiB", "10gib"), ("8 GiB", "8gib"), ("4 GiB", "4gib")):
        d = json.loads((HERE / "data" / f"basalt-mtp-1gpu-expert-ram-{f}.json").read_text())
        m = sorted(median(r[field] for r in p["runs"] if r["test"] == test) for p in d["passes"])
        out.append((label, "mtp", median(m), m[0], m[-1]))
    return out


chart(series_ram("65K", "pp_tps"), 5000, 1000, "prefill, tok/s", 0,
      "Basalt · MTP prefill by expert RAM cap: ~65K-token prompt", "fig4-expert-ram.svg", legend=False)
