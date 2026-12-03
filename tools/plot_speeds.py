"""Draw docs/speeds.svg: single-stream decode and prefill speed per model, GPU and engine.

usage: python3 tools/plot_speeds.py [OUT.svg]

The numbers are the 2K-token-prompt column of the tables in docs/model-benchmarks.md
(bench_openai.py, one stream, one card). Add a model by adding a row to ROWS.
Standard library only.
"""
import sys

# (model, GPU, reference engine name, reference decode, reference prefill, this engine decode, prefill)
ROWS = [
    ("Ternary Bonsai 2 27B (PTQ1_0)", "RTX 3080", "llama.cpp fork, MTP draft", 89.4, 1134, 92.6, 1262),
    ("Ternary Bonsai 2 27B (PTQ1_0)", "RTX 3090", "llama.cpp fork, MTP draft", 91.7, 1193, 100.5, 1288),
    ("Inkling-2-Mini (UD-Q4_K_XL)", "RTX 3090", "llama.cpp", 75.9, 1386, 112.8, 2064),
]
SERIES = [("decodrs", "s1"), ("reference server", "s2")]

W, LEFT, PLOT, BAR, GAP, GROUP = 900, 300, 500, 16, 2, 22
STYLE = """
  .bg{fill:#ffffff} .ink{fill:#191919} .sub{fill:#666666} .grid{stroke:#e6e6e6}
  .s1{fill:#257de0} .s2{fill:#f47230}
  text{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;font-size:12px}
  .title{font-size:14px;font-weight:600} .val{font-variant-numeric:tabular-nums}
  @media (prefers-color-scheme: dark){
    .bg{fill:#191919} .ink{fill:#efefef} .sub{fill:#9c9c9c} .grid{stroke:#333333}
    .s1{fill:#338ced} .s2{fill:#e76624}
  }
"""


def bar(x, y, w, cls):
    """A bar square at the baseline with a 4px rounded data end."""
    r = min(4, w)
    return (f'<path class="{cls}" d="M{x},{y}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{BAR - 2 * r}'
            f'a{r},{r} 0 0 1 -{r},{r}h-{w - r:.1f}z"/>')


def panel(y0, title, unit, pick, vmax, ticks):
    out = [f'<text class="ink title" x="16" y="{y0}">{title}, {unit}</text>']
    top = y0 + 14
    height = len(ROWS) * (2 * BAR + GAP + GROUP) - GROUP
    for t in ticks:
        x = LEFT + PLOT * t / vmax
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + height}"/>')
        out.append(f'<text class="sub" x="{x:.1f}" y="{top + height + 16}" text-anchor="middle">{t:,}</text>')
    y = top
    for row in ROWS:
        ref, ours = pick(row)
        out.append(f'<text class="ink" x="{LEFT - 10}" y="{y + BAR - 3}" text-anchor="end">{row[0]}</text>')
        out.append(f'<text class="sub" x="{LEFT - 10}" y="{y + 2 * BAR + GAP - 3}" text-anchor="end">'
                   f'{row[1]} · vs {row[2]}</text>')
        for value, cls in ((ours, "s1"), (ref, "s2")):
            w = PLOT * value / vmax
            out.append(bar(LEFT, y, w, cls))
            out.append(f'<text class="ink val" x="{LEFT + w + 6:.1f}" y="{y + BAR - 4}">{value:,g}</text>')
            y += BAR + GAP
        y += GROUP - GAP
    return "\n".join(out), top + height + 30


def main(path):
    body = [f'<text class="ink title" x="16" y="24" style="font-size:16px">'
            'Single-stream speed, one card, 2K-token prompt</text>']
    x = 16
    for name, cls in SERIES:
        body.append(f'<rect class="{cls}" x="{x}" y="36" width="12" height="12" rx="2"/>')
        body.append(f'<text class="sub" x="{x + 18}" y="46">{name}</text>')
        x += 40 + 7 * len(name)
    a, y = panel(78, "Decode", "tok/s", lambda r: (r[3], r[5]), 125, [0, 25, 50, 75, 100, 125])
    b, y = panel(y + 16, "Prefill", "tok/s", lambda r: (r[4], r[6]), 2500, [0, 500, 1000, 1500, 2000, 2500])
    body += [a, b]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {y}" width="{W}" height="{y}" role="img" '
           'aria-label="Decode and prefill tokens per second for each model, this engine against its reference server">\n'
           f'<style>{STYLE}</style>\n<rect class="bg" width="{W}" height="{y}" rx="8"/>\n' + "\n".join(body) + "\n</svg>\n")
    with open(path, "w") as f:
        f.write(svg)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/speeds.svg")
