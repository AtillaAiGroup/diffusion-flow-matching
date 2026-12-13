"""Dependency-free SVG scatter panels for generated vs. real samples."""
from __future__ import annotations


def scatter_svg(panels, size=260, lim=2.2, title="diffusion-flow-matching"):
    """panels: list of (label, points, color). Returns an SVG string."""
    cols = min(len(panels), 3)
    rows = (len(panels) + cols - 1) // cols
    width, height = cols * size, rows * (size + 24) + 30
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="sans-serif">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text x="{width/2}" y="20" text-anchor="middle" font-size="15" '
           f'font-weight="bold" fill="#1a1a1a">{title}</text>']
    for idx, (label, points, color) in enumerate(panels):
        ox = (idx % cols) * size
        oy = 30 + (idx // cols) * (size + 24)
        out.append(f'<rect x="{ox+6}" y="{oy}" width="{size-12}" height="{size-12}" '
                   f'fill="#fafafa" stroke="#dddddd"/>')
        for x, y in points:
            cx = ox + size / 2 + (x / lim) * (size / 2 - 10)
            cy = oy + size / 2 - (y / lim) * (size / 2 - 10)
            if ox + 6 <= cx <= ox + size - 6 and oy <= cy <= oy + size - 12:
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="1.6" '
                           f'fill="{color}" fill-opacity="0.55"/>')
        out.append(f'<text x="{ox + size/2}" y="{oy + size + 8}" text-anchor="middle" '
                   f'font-size="12" fill="#333333">{label}</text>')
    out.append("</svg>")
    return "\n".join(out)
