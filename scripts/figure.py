"""Minimal SVG primitives for paper figures. All labels remain selectable text."""
from pathlib import Path
from xml.sax.saxutils import escape
import argparse

INK = "#1a2026"
MUTED = "#515b62"
LIGHT = "#dce1e4"
BLUE = "#174f95"
RUST = "#b54322"
SERIF = "Georgia, Times New Roman, Times, serif"
SANS = "Arial, Helvetica, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif"


class Figure:
    def __init__(self, width, height, title, description):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
        ]

    def text(self, x, y, value, size=17, color=INK, align="start", bold=False, serif=False, italic=False):
        family = SERIF if serif else SANS
        self.items.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" text-anchor="{align}" '
                          f'font-family="{family}" font-size="{size}" font-weight="{700 if bold else 400}" '
                          f'font-style="{"italic" if italic else "normal"}">{escape(str(value))}</text>')

    def path(self, points, color=INK, width=1, dash="", opacity=1):
        d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in points)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
                          f'stroke-linejoin="round" opacity="{opacity}"{extra}/>')

    def line(self, x, y, u, v, *args, **kwargs):
        self.path([(x, y), (u, v)], *args, **kwargs)

    def point(self, x, y, color, r=5.5, square=False):
        geom = (f'rect x="{x-r:.2f}" y="{y-r:.2f}" width="{2*r}" height="{2*r}"' if square
                else f'circle cx="{x:.2f}" cy="{y:.2f}" r="{r}"')
        self.items.append(f'<{geom} stroke="white" stroke-width="1.7" fill="{color}"/>')

    def svg(self):
        return "\n".join([*self.items, "</svg>", ""])


def render(plot, filename, description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("docs") / filename)
    args = p.parse_args()
    data = plot(args.reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(data, encoding="utf8", newline="\n")
