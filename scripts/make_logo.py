"""Regenerate the ChronoRAG logo SVGs in assets/logo/.

The mark: three rows of document-version bars sliced by a red "as-of" cursor.
In each row, the version in force at that moment is lit; the others are dim.
The wordmark is set in Inter Display SemiBold (SIL Open Font License) and
converted to outlines, so it renders identically without the font installed.

    pip install fonttools
    python scripts/make_logo.py path/to/InterDisplay-SemiBold.otf
"""
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

RED = "#e5484d"

def icon(bg="#141414", lit="#f4f4f4", dim="#4b4b4b", size=128, x=0, y=0, s=1.0):
    """Version bars sliced by an as-of cursor; the segment in force at that moment is lit."""
    rows = [  # (y, [(x0, x1, lit?)])
        (34, [(22, 56, False), (60, 106, True)]),
        (57, [(22, 80, True), (84, 106, False)]),
        (80, [(22, 46, False), (50, 66, False), (70, 106, True)]),
    ]
    g = [f'<g transform="translate({x} {y}) scale({s})">',
         f'<rect width="128" height="128" rx="30" fill="{bg}"/>',
         '<rect x="1" y="1" width="126" height="126" rx="29" fill="none" stroke="#ffffff" stroke-opacity=".09" stroke-width="2"/>']
    for ry, segs in rows:
        for x0, x1, on in segs:
            g.append(f'<rect x="{x0}" y="{ry}" width="{x1 - x0}" height="14" rx="7" fill="{lit if on else dim}"/>')
    g.append(f'<rect x="69.5" y="24" width="5" height="82" rx="2.5" fill="{RED}"/>')
    g.append(f'<circle cx="72" cy="21" r="8" fill="{RED}"/>')
    g.append(f'<circle cx="72" cy="21" r="3" fill="{bg}"/>')
    g.append('</g>')
    return "\n".join(g)

def text_path(text, font_path, size, x, y, fill, tracking=0):
    font = TTFont(font_path)
    gs, cmap, hmtx = font.getGlyphSet(), font.getBestCmap(), font["hmtx"]
    upm = font["head"].unitsPerEm
    k = size / upm
    out, cx = [], x
    for ch in text:
        gname = cmap[ord(ch)]
        pen = SVGPathPen(gs)
        gs[gname].draw(TransformPen(pen, (k, 0, 0, -k, cx, y)))
        d = pen.getCommands()
        if d:
            out.append(d)
        cx += hmtx[gname][0] * k + tracking
    return f'<path d="{" ".join(out)}" fill="{fill}"/>', cx

import os, sys
FONT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CHRONORAG_LOGO_FONT", "InterDisplay-SemiBold.otf")

def wordmark(ink, mute, bg_icon="#141414", lit="#f4f4f4", dim="#4b4b4b"):
    p1, x1 = text_path("Chrono", FONT, 64, 120, 80, ink, tracking=-1.2)
    p2, x2 = text_path("RAG", FONT, 64, x1 + 2, 80, mute, tracking=-0.6)
    w = int(x2 + 6)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} 104" width="{w * 2}" height="208" role="img" aria-label="ChronoRAG">\n'
            f'<title>ChronoRAG</title>\n{icon(bg_icon, lit, dim, s=104 / 128)}\n{p1}\n{p2}\n</svg>\n')

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "logo")
open(os.path.join(OUT, "icon.svg"), "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128" role="img" aria-label="ChronoRAG"><title>ChronoRAG</title>\n{icon()}\n</svg>\n')
open(os.path.join(OUT, "wordmark-light.svg"), "w").write(wordmark("#1c1c1c", "#8a8a8a"))   # for light backgrounds
open(os.path.join(OUT, "wordmark-dark.svg"), "w").write(wordmark("#ededed", "#8f8f8f", bg_icon="#262626", dim="#5a5a5a"))  # for dark backgrounds
print("ok")
