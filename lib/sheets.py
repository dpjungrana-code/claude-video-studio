"""Cast design sheet for a project (lead's five heads, full figures, hands, props, palette)."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from kit import Mat, at_scale, hand, seed_for, shape
from kit.palette import *                                   # noqa
from kit.sprite import P as PI, S as SI, render_layer, Part
from kit.finish import old_cartoon, to_u8
import lib.cast as C
import lib.sets as Z

LABEL_FONT = next((f for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
                   if os.path.exists(f)), "/System/Library/Fonts/Supplemental/Arial Bold.ttf")


def design_sheet(pj, out):
    Wd, Hd = 2160, 3000
    cast = pj.get("cast", {})
    lead = cast.get("lead", "abe")
    others = []
    for k in ("guards", "reactors"):
        for n in cast.get(k, []):
            if n != lead and n not in others:
                others.append(n)
    items, labels = [], []
    bgsvg = '<rect x="0" y="0" width="%d" height="%d" fill="%s"/>' % (Wd, Hd, CREAM)
    items += SI(bgsvg)
    heads = [("neutral / speaking", C.expr("speak", mo=0.4)), ("blink", C.expr("blink")),
             ("earnest passion", C.expr("passion")), ("sudden shock", C.expr("shock")),
             ("solemn stillness", C.expr("solemn"))]
    for i, (nm, E) in enumerate(heads):
        cx = 216 + i * 432
        items += PI(C.head_part(lead, E, 1.45), Mat.T(cx, 420) @ Mat.S(1.45))
        labels.append((cx, 700, nm))
    labels.append((Wd // 2, 60, "%s - lead heads, cast, hands, props" % pj.get("title", lead)))
    figs = [lead] + others[:3]
    for i, nm in enumerate(figs):
        x = 300 + i * 520
        P = dict(E=C.expr("neutral"), armL=(-130, 300, 90, "relax", False), armR=(130, 300, 90, "relax", False))
        items += C.figure(nm, P, Mat.T(x, 1100) @ Mat.S(0.55), 0.55)
        labels.append((x, 1700, nm))
    hs = 2.3
    for i, (pose, lit) in enumerate([("open", True), ("grip", True), ("fist", False), ("spread", False)]):
        x = 170 + i * 270
        items += PI(Part("sheet|hand|%s" % pose, (lambda pose=pose, lit=lit, i=i: _hand(pose, lit, i, hs)), hs,
                         cat="sheet"), Mat.T(x, 1900) @ Mat.R(90) @ Mat.S(hs))
        labels.append((x, 2130, "%s (%s)" % (pose, "lit" if lit else "shade")))
    items += PI(Z.podium_part(300, 160, 40, 9), Mat.T(1340, 1950))
    items += Z.flag(1600, 1790, 260, 80, 0.3, 99)
    items += Z.smoke(0.6, 1960, 1980, seed_for("sheet_smoke"), 1.0, 0.8, 60)
    sw = [INK, FINE, COBALT, SKIN, SKIN_D, SKIN_L, CREAM, CRIMSON, GOLD, LILAC, SKY, SHADOW]
    names = ["ink", "fine", "cobalt", "salmon", "shade", "light", "cream", "crimson", "gold", "lilac", "sky", "shadow"]
    sv = ""
    with at_scale(1.0):
        for i, col in enumerate(sw):
            x, y = 110 + (i % 6) * 330, 2300 + (i // 6) * 330
            sv += shape(Z.rect(x, y, x + 240, y + 200), col, seed_for(names[i]), w=3.6, smooth=False)
            labels.append((x + 120, y + 215, "%s %s" % (names[i], col)))
    items += SI(sv)
    pm = render_layer(items, Wd, Hd)
    img = old_cartoon(pm[..., :3] + (1 - pm[..., 3:4]), 0.0, 0)
    im = Image.fromarray(to_u8(img))
    d = ImageDraw.Draw(im)
    f1, f2 = ImageFont.truetype(LABEL_FONT, 28), ImageFont.truetype(LABEL_FONT, 46)
    for x, y, txt in labels:
        fnt = f2 if y < 100 else f1
        d.text((x - d.textlength(txt, font=fnt) / 2, y), txt, fill=(23, 11, 8), font=fnt)
    im.save(out)
    return out


def _hand(pose, lit, i, hs):
    with at_scale(hs):
        return hand(pose, lit=lit, seed=seed_for("sheet_hand%d" % i), under=C.mic_svg(hs) if pose == "grip" else "")
