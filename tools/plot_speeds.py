"""Draw the README charts: docs/speeds.svg (single stream) and docs/agentic.svg (agent benchmark).

usage: python3 tools/plot_speeds.py [OUT_DIR]

The numbers are those of the README tables and docs/model-benchmarks.md. Add a model by adding
a row to SINGLE and AGENTIC; a value of None draws no bar and prints the row's note instead.
Standard library only.
"""
import sys

# Series: (legend name, css class). The colour follows the server, in both charts.
REF, ONE, AG1, AG2 = ("reference server", "s-ref"), ("decodrs, single-request server", "s-one"), \
    ("decodrs agentic, one card", "s-ag1"), ("decodrs agentic, two cards", "s-ag2")

# (model, GPU and reference, note for missing bars, {series: (decode, prefill)}) at the 2K-token prompt
SINGLE = [
    ("Ternary Bonsai 2 27B (PTQ1_0)", "RTX 3080 · vs llama.cpp fork, MTP draft", "",
     {ONE: (92.6, 1262), REF: (89.4, 1134)}),
    ("Ternary Bonsai 2 27B (PTQ1_0)", "RTX 3090 · vs llama.cpp fork, MTP draft", "",
     {ONE: (100.5, 1288), REF: (91.7, 1193)}),
    ("Inkling-2-Mini (UD-Q4_K_XL)", "RTX 3090 · vs llama.cpp", "",
     {ONE: (115.6, 2050), REF: (75.9, 1386)}),
    ("Qwen3.8-Flash-Next (GSQ-RCO Q2_0)", "2x RTX 3090, split · vs llama.cpp", "",
     {ONE: (102.5, 3239), REF: (75.7, 1751)}),
    ("Qwen3.8-Flash-Next Coder (256 experts)", "2x RTX 3090, split · vs llama.cpp", "",
     {ONE: (85.3, 2908), REF: (69.1, 1615)}),
    ("Qwen4-35B-A3B (UD-IQ4_XS)", "RTX 3090 · vs llama.cpp · provisional", "",
     {ONE: (151.4, 3121), REF: (109.0, 2760)}),
    ("Qwen4-35B-A3B + DFlash2 (UD-IQ4_XS)", "RTX 3090 · vs llama.cpp · provisional", "",
     {ONE: (189.7, 3088), REF: (109.0, 2760)}),
    ("Muse-Glimmer-1.5-30B (INT4-Q4_K)", "RTX 3090 · vs llama.cpp", "",
     {ONE: (48.4, 1466), REF: (46.5, 1313)}),
    ("NemoChonk-Nano-95B-A7B (UD-IQ3_XXS)", "2x RTX 3090, split · vs llama.cpp", "",
     {ONE: (125.0, 3921), REF: (97.8, 1791)}),
]
# (model, sub-label, note, {series: wall seconds}); best of two runs where two were made
AGENTIC = [
    ("Ternary Bonsai 2 27B (PTQ1_0)", "RTX 3090s · vs llama.cpp fork -np 8, one card", "not measured",
     {REF: 130.0, ONE: 76.5, AG1: 52.8, AG2: 43.9}),
    ("Inkling-2-Mini (UD-Q4_K_XL)", "RTX 3090s · vs llama.cpp -np 8, one card", "not measured",
     {REF: 100.6, ONE: 69.8, AG1: 38.2, AG2: 31.4}),
    ("Qwen3.8-Flash-Next (GSQ-RCO Q2_0)", "vs llama.cpp -np 8, split over two cards", "not applicable (does not fit one card)",
     {REF: 68.2, ONE: None, AG1: None, AG2: 31.3}),
    ("Qwen3.8-Flash-Next Coder (256 experts)", "vs llama.cpp -np 8, split over two cards", "not applicable (does not fit one card)",
     {REF: 71.7, ONE: None, AG1: None, AG2: 33.7}),
    ("Qwen4-35B-A3B (UD-IQ4_XS)", "vs llama.cpp -np 8, one card · provisional", "not measured",
     {REF: 50.1, ONE: None, AG1: 26.9, AG2: 34.5}),
]

W, LEFT, PLOT, BAR, GAP, GROUP = 940, 330, 500, 14, 2, 20
STYLE = """
  .bg{fill:#ffffff} .ink{fill:#191919} .sub{fill:#666666} .grid{stroke:#e6e6e6}
  .s-ref{fill:#f47230} .s-one{fill:#257de0} .s-ag1{fill:#00b894} .s-ag2{fill:#6a4ce2}
  text{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;font-size:12px}
  .title{font-size:14px;font-weight:600} .head{font-size:16px;font-weight:600}
  .val{font-variant-numeric:tabular-nums} .note{font-style:italic}
  @media (prefers-color-scheme: dark){
    .bg{fill:#191919} .ink{fill:#efefef} .sub{fill:#9c9c9c} .grid{stroke:#333333}
    .s-ref{fill:#e76624} .s-one{fill:#338ced} .s-ag1{fill:#00a888} .s-ag2{fill:#9887ef}
  }
"""


def bar(x, y, w, cls):
    """A bar square at the baseline with a 4px rounded data end."""
    r = min(4, w)
    return (f'<path class="{cls}" d="M{x},{y}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{BAR - 2 * r}'
            f'a{r},{r} 0 0 1 -{r},{r}h-{w - r:.1f}z"/>')


def panel(y0, title, rows, series, pick, vmax, ticks):
    """One panel of grouped horizontal bars; returns (svg text, next y)."""
    out = [f'<text class="ink title" x="16" y="{y0}">{title}</text>']
    top = y0 + 14
    group_h = len(series) * (BAR + GAP) - GAP
    height = len(rows) * (group_h + GROUP) - GROUP
    for t in ticks:
        x = LEFT + PLOT * t / vmax
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + height}"/>')
        out.append(f'<text class="sub" x="{x:.1f}" y="{top + height + 16}" text-anchor="middle">{t:,}</text>')
    y = top
    for model, sub, note, values in rows:
        mid = y + group_h / 2
        out.append(f'<text class="ink" x="{LEFT - 10}" y="{mid - 3:.1f}" text-anchor="end">{model}</text>')
        out.append(f'<text class="sub" x="{LEFT - 10}" y="{mid + 12:.1f}" text-anchor="end">{sub}</text>')
        for s in series:
            value = pick(values.get(s))
            if value is None:
                out.append(f'<text class="sub note" x="{LEFT + 6}" y="{y + BAR - 3}">{s[0]}: {note}</text>')
            else:
                w = PLOT * value / vmax
                out.append(bar(LEFT, y, w, s[1]))
                out.append(f'<text class="ink val" x="{LEFT + w + 6:.1f}" y="{y + BAR - 3}">{value:,g}</text>')
            y += BAR + GAP
        y += GROUP - GAP
    return "\n".join(out), top + height + 30


def legend(series, y):
    out, x = [], 16
    for name, cls in series:
        out.append(f'<rect class="{cls}" x="{x}" y="{y}" width="12" height="12" rx="2"/>')
        out.append(f'<text class="sub" x="{x + 18}" y="{y + 10}">{name}</text>')
        x += 40 + 6.6 * len(name)
    return out


def write(path, heading, label, series, panels):
    body = [f'<text class="ink head" x="16" y="24">{heading}</text>'] + legend(series, 36)
    y = 78
    for args in panels:
        text, y = panel(y, *args)
        body.append(text)
        y += 16
    y -= 16
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {y}" width="{W}" height="{y}" role="img" '
           f'aria-label="{label}">\n<style>{STYLE}</style>\n<rect class="bg" width="{W}" height="{y}" rx="8"/>\n'
           + "\n".join(body) + "\n</svg>\n")
    with open(path, "w") as f:
        f.write(svg)
    print(f"wrote {path}")


def main(out_dir):
    both = [ONE, REF]
    write(f"{out_dir}/speeds.svg", "Single-stream speed at a 2K-token prompt",
          "Decode and prefill tokens per second for each model, decodrs against its reference server", both,
          [("Decode, tok/s (higher is better)", SINGLE, both, lambda v: v and v[0], 200, [0, 50, 100, 150, 200]),
           ("Prefill, tok/s (higher is better)", SINGLE, both, lambda v: v and v[1], 4000,
            [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000])])
    four = [REF, ONE, AG1, AG2]
    write(f"{out_dir}/agentic.svg", "Agent benchmark: a lead agent and six subagents, 34 requests",
          "Wall time of the agent benchmark for each model and server", four,
          [("Wall time, seconds (lower is better)", AGENTIC, four, lambda v: v, 150, [0, 25, 50, 75, 100, 125, 150])])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs")
