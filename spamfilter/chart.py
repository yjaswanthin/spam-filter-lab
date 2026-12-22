"""Render the README figure from the exported threshold sweep."""

import json

from .model import ROOT, WEB


def render(report):
    result = report["test"]
    chosen = result["threshold"]
    rows = [(t, tp / (tp + fp), tp / (tp + fn))
            for t, tp, fp, fn, _ in report["curve"] if .05 <= t <= .95]
    navy, muted, blue, teal = "#132443", "#4e6280", "#234fd7", "#04766d"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="392" viewBox="0 0 940 392" '
        'font-family="DejaVu Sans,Arial,sans-serif" role="img" aria-labelledby="title desc">',
        '<title id="title">Precision and recall by decision threshold</title>',
        f'<desc id="desc">The validation cutoff of {chosen:.2f} gives {result["precision"]:.2%} '
        f'precision and {result["recall"]:.2%} recall on the test set.</desc>',
        '<rect x="1" y="1" width="938" height="390" rx="18" fill="#f8faff" stroke="#d9e2f1"/>',
    ]

    def x(t):
        return round(88 + 804 * (t - .05) / .90, 2)

    def y(metric):
        return round(78 + 194 * (1 - metric) / .08, 2)

    def label(a, b, text, size=16, color=muted, weight=400, anchor="start"):
        svg.append(f'<text x="{a}" y="{b}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{text}</text>')

    label(32, 42, "Decision threshold", 23, navy, 700)
    label(900, 41, f'Enron-Spam  /  {report["splits"]["test"]["total"]:,} held-out emails', anchor="end")
    for percent in (92, 94, 96, 98, 100):
        yy = y(percent / 100)
        svg.append(f'<path d="M88 {yy}H892" stroke="#d4dff0"/>')
        label(73, yy + 5, f"{percent}%", anchor="end")
    for t in (.05, .20, .35, .50, .65, .80, .95):
        svg.append(f'<path d="M{x(t)} 78V272" stroke="#d4dff0" stroke-dasharray="3 4"/>')
        label(x(t), 302, f"{t:.2f}", anchor="middle")
    svg.append(f'<path d="M{x(chosen)} 70V274" stroke="{navy}" stroke-dasharray="4 4" stroke-width="1.6"/>')
    for index, key, color, dash in [(1, "precision", blue, "none"), (2, "recall", teal, "8 6")]:
        points = " ".join(f"{x(row[0])},{y(row[index])}" for row in rows)
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3.8" '
                   f'stroke-dasharray="{dash}" stroke-linejoin="round" stroke-linecap="round"/>')
        svg.append(f'<circle cx="{x(chosen)}" cy="{y(result[key])}" r="6" fill="{color}" '
                   'stroke="white" stroke-width="2"/>')
    svg.append('<path d="M32 326H908" stroke="#d4dff0"/>')
    label(32, 365, f"Cutoff {chosen:.2f}", 18, navy, 700)
    svg.append(f'<path d="M226 359h32" stroke="{blue}" stroke-width="4"/>')
    label(272, 365, f'Precision {result["precision"]:.2%}', 18, blue, 700)
    svg.append(f'<path d="M502 359h32" stroke="{teal}" stroke-width="4" stroke-dasharray="7 4"/>')
    label(546, 365, f'Recall {result["recall"]:.2%}', 18, teal, 700)
    label(902, 365, f'F1 {result["f1"]:.2%}', 18, navy, 700, "end")
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    report = json.loads((WEB / "metrics.json").read_text(encoding="utf-8"))
    (ROOT / "assets" / "thresholds.svg").write_text(render(report), encoding="utf-8")
