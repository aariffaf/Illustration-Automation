"""ai_export.py : Illustrator version of a New-method SVG.
The browser file keeps the colour shapes once inside <defs> (<g id="paint">) and draws them twice with
<use href="#paint"> (a blurred copy + a crisp copy under a feathered mask). Illustrator reads only SVG 1.1
xlink:href, so it drops both copies and only the pen lines / streaks stay visible. Here the colour shapes are
written out once as plain paths (no blur, no mask, no <use>); pen lines, streaks and sharp letters stay on top."""
import re


def for_illustrator(svg: str) -> str:
    p0 = svg.find('<g id="paint">')
    if p0 < 0:
        return svg                                      # nothing reused: already plain
    d_end = svg.find("</defs>", p0)
    f0 = svg.find("<filter", p0)
    p1 = svg.rfind("</g>", p0, f0 if 0 < f0 < d_end else d_end) + 4   # paint group holds only paths
    paint = svg[p0:p1].replace('<g id="paint">', '<g id="colour-shapes">', 1)
    out = svg[:p0] + svg[d_end:]                        # defs keep only the gradients
    out = re.sub(r'<use href="#paint"[^>]*/>\s*', "", out)
    out = out.replace("</defs>", "</defs>\n" + paint, 1)
    return out


if __name__ == "__main__":
    import sys
    src, dst = sys.argv[1], sys.argv[2]
    open(dst, "w", encoding="utf-8").write(for_illustrator(open(src, encoding="utf-8").read()))
