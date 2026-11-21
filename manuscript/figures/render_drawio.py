"""Render the manuscript's .drawio diagrams to PNG/PDF with matplotlib (no draw.io install needed).

    python manuscript/figures/render_drawio.py

Handles the subset of draw.io used here: rounded boxes, a cylinder, swimlane containers, orthogonal edges with
optional labels and exit/entry points. For a pixel-exact draw.io rendering, open the .drawio file in draw.io and
use File > Export as.
"""
import html
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent


def style_of(s):
    out = {}
    for part in (s or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
        elif part:
            out[part] = "1"
    return out


def lines_of(value):
    """-> list of (text, bold, size) from a draw.io HTML label."""
    v = html.unescape(value or "")
    out = []
    small = False
    for seg in re.split(r"<br\s*/?>", v):
        if "font-size:12px" in seg:
            small = True
        bold = "<b>" in seg or (not small and "<font" not in seg and "</b>" in seg)
        txt = re.sub(r"<[^>]+>", "", seg).strip()
        if txt:
            out.append((txt, bold and not small, 11 if small else 13))
    return out


def render(path):
    root = ET.parse(path).getroot()
    cells = {c.get("id"): c for c in root.iter("mxCell")}
    box = {}

    def absgeom(cid):
        if cid in box:
            return box[cid]
        c = cells[cid]
        g = c.find("mxGeometry")
        x, y = float(g.get("x", 0)), float(g.get("y", 0))
        p = c.get("parent")
        if p in cells and cells[p].get("vertex") == "1":
            px, py, _, _ = absgeom(p)
            x, y = x + px, y + py
        box[cid] = (x, y, float(g.get("width")), float(g.get("height")))
        return box[cid]

    verts = [c for c in cells.values() if c.get("vertex") == "1"]
    for c in verts:
        absgeom(c.get("id"))
    W = max(x + w for x, y, w, h in box.values()) + 30
    H = max(y + h for x, y, w, h in box.values()) + 30
    s = 1 / 100
    fig, ax = plt.subplots(figsize=(W * s * 0.75, H * s * 0.75))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    plt.rcParams["font.family"] = "DejaVu Sans"

    for c in sorted(verts, key=lambda c: 0 if "swimlane" in (c.get("style") or "") else 1):
        st = style_of(c.get("style"))
        x, y, w, h = box[c.get("id")]
        fill = st.get("fillColor", "#FFFFFF")
        edge = st.get("strokeColor", "#333333")
        edge = "none" if edge == "none" else edge
        ls = "--" if st.get("dashed") == "1" else "-"
        fc = st.get("fontColor", "#0F172A")
        if "swimlane" in st:
            head = float(st.get("startSize", 26))
            ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, lw=1))
            ax.plot([x, x + w], [y + head, y + head], color=edge, lw=1)
            ax.text(x + w / 2, y + head / 2, html.unescape(c.get("value", "")), ha="center", va="center",
                    fontsize=6.6, fontweight="bold", color=fc)
            continue
        if st.get("shape") == "cylinder3":
            e = 16
            ax.add_patch(Rectangle((x, y + e / 2), w, h - e, facecolor=fill, edgecolor="none"))
            ax.plot([x, x], [y + e / 2, y + h - e / 2], color=edge, lw=1.2)
            ax.plot([x + w, x + w], [y + e / 2, y + h - e / 2], color=edge, lw=1.2)
            ax.add_patch(Ellipse((x + w / 2, y + h - e / 2), w, e, facecolor=fill, edgecolor=edge, lw=1.2))
            ax.add_patch(Rectangle((x + 1, y + h / 2), w - 2, h / 2 - e / 2, facecolor=fill, edgecolor="none"))
            ax.add_patch(Ellipse((x + w / 2, y + e / 2), w, e, facecolor=fill, edgecolor=edge, lw=1.2))
            ty = y + h / 2 + 4
        else:
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", facecolor=fill,
                                        edgecolor=edge, lw=1.2, linestyle=ls))
            ty = y + h / 2
        ls_ = lines_of(c.get("value"))
        lh = 15
        top = ty - (len(ls_) - 1) * lh / 2
        for i, (t, b, fs) in enumerate(ls_):
            ax.text(x + w / 2, top + i * lh, t, ha="center", va="center", fontsize=fs * 0.5,
                    fontweight="bold" if b else "normal", color=fc)

    for c in cells.values():
        if c.get("edge") != "1":
            continue
        st = style_of(c.get("style"))
        sx, sy, sw, sh = box[c.get("source")]
        tx, ty_, tw, th = box[c.get("target")]
        col = st.get("strokeColor", "#475569")
        ls = "--" if st.get("dashed") == "1" else "-"
        if "exitX" in st and "entryX" in st:
            p0 = (sx + float(st["exitX"]) * sw, sy + float(st["exitY"]) * sh)
            p1 = (tx + float(st["entryX"]) * tw, ty_ + float(st["entryY"]) * th)
            pts = [p0, (p1[0], p0[1]), p1]
        elif tx >= sx + sw - 5:
            p0 = (sx + sw, sy + sh / 2)
            p1 = (tx, ty_ + th / 2)
            mx = (p0[0] + p1[0]) / 2
            pts = [p0, (mx, p0[1]), (mx, p1[1]), p1]
        elif ty_ >= sy + sh:
            cx = (max(sx, tx) + min(sx + sw, tx + tw)) / 2
            pts = [(cx, sy + sh), (cx, ty_)]
        else:
            cx = (max(sx, tx) + min(sx + sw, tx + tw)) / 2
            pts = [(cx, sy), (cx, ty_ + th)]
        xs, ys = zip(*pts)
        ax.plot(xs[:-1] + (xs[-1],), ys, color=col, lw=1.3, linestyle=ls, solid_capstyle="round")
        ax.annotate("", xy=pts[-1], xytext=pts[-2],
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, mutation_scale=12, shrinkA=0, shrinkB=0))
        if c.get("value"):
            i = len(pts) // 2
            lx, ly = (pts[i - 1][0] + pts[i][0]) / 2, (pts[i - 1][1] + pts[i][1]) / 2
            ax.text(lx, ly, c.get("value"), ha="center", va="center", fontsize=6.2, color="#334155",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", path.with_suffix(".png").name)


if __name__ == "__main__":
    for p in sorted(HERE.glob("*.drawio")):
        render(p)
    sys.exit(0)
