"""IMG_3588.jpg -> build/assets/tiktok_clean.png: remove the hand-drawn red marker.

The iOS marker is a semi-transparent normal-blend pen (~75 % opacity).  Measured from the
image: white under one layer of marker = BGR (72, 91, 203), black under it = (15, 28, 117);
the double layer where strokes cross matches applying the same blend twice.  So per pixel
  observed = a*(B + K*orig) + (1-a)*orig      (B = black-under, K = (white-under - B)/255)
with coverage a from how red the pixel is; we invert it (twice where strokes cross).
TikTok's own red UI (hue 170-180) is never touched: the marker is hue 0-12.
The original file is never written."""
import os
import cv2
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
B = np.array([15.0, 28.0, 117.0])
K = (np.array([72.0, 91.0, 203.0]) - B) / 255.0
SAT_FULL = 1 - 72.0 / 203.0                      # saturation of white-under-marker


EMOJI = [(700, 780, 400, 500), (860, 925, 590, 670), (755, 825, 380, 460)]   # y0,y1,x0,x1 kept as is


def marker_mask(img, region=None, hue_max=12):
    hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] <= hue_max) & (hsv[..., 1] > 40) & (hsv[..., 2] > 25)
    m[:700] = False
    m[1395:] = False
    for y0, y1, x0, x1 in EMOJI:
        m[y0:y1, x0:x1] = False
    if region is not None:
        m &= region
    m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    o = img.astype(np.float64)
    sat = 1 - o.min(2) / np.maximum(o.max(2), 1)
    red = (o[..., 2] >= o[..., 1]) & (o[..., 2] >= o[..., 0])
    a = np.clip(sat / SAT_FULL, 0, 1) * red * m
    return m, cv2.GaussianBlur(a, (3, 3), 0) * m


def unblend(img, region=None, hue_max=12):
    m, a = marker_mask(img, region, hue_max)
    o = img.astype(np.float64)
    a3 = a[..., None]
    orig = (o - a3 * B) / (1 - a3 + a3 * K)
    out = np.where(m[..., None], orig, o)
    return np.clip(out, 0, 255), m


def main():
    im = cv2.imread(os.path.join(H, "IMG_3588.jpg"))
    out, m = unblend(im)
    region = cv2.dilate(m.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    for _ in range(5):                           # crossings / strokes drawn over twice
        out, mk = unblend(out, region, hue_max=20)
        m |= mk
        if mk.sum() < 50:
            break
    # everything under the marker is neutral UI (text, grey icons, white) except TikTok's
    # pink-red icons: neutralise the rest (inversion noise tints it teal/orange)
    u8 = np.clip(out, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(u8, cv2.COLOR_BGR2HSV)
    pink = (hsv[..., 0] >= 165) & (hsv[..., 1] > 70)
    neu = m & ~pink
    # brightness-only recovery for fully covered pixels, independent of how many layers
    # were drawn: local "white under the marker" W = brightest red channel among fully
    # covered neighbours, black level = W * 117/203 (measured), map R between them.
    f = im.astype(np.float32)
    sat0 = 1 - f.min(2) / np.maximum(f.max(2), 1)
    core = m & (sat0 > 0.5) & (f[..., 2] > f[..., 1])
    core = cv2.erode(core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    R = f[..., 2]
    Wm = cv2.dilate(np.where(core, R, 0).astype(np.float32),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    lum = np.clip((R - 0.576 * Wm) / np.maximum(Wm * 0.424, 1) * 255, 0, 255)
    gray = out.mean(2)
    gray = np.where(core & (Wm > 60), lum, gray)
    u8[neu] = gray[neu].astype(np.uint8)[:, None]
    den = cv2.bilateralFilter(u8, 7, 40, 5)      # K~0.25 amplifies JPEG noise ~4x: calm it
    u8[m] = den[m]
    g = cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(u8, cv2.COLOR_BGR2HSV)
    # tab-icon row: TikTok's grey outline icons never go darker than ~75
    tab = np.zeros_like(m)
    tab[1125:1212] = True
    t = m & tab & ~pink
    u8[t] = (75 + u8[t].astype(np.float32) * (180 / 255.0)).astype(np.uint8)
    # leftover marker haze over plain UI -> local background (white or the pill grey)
    bg = cv2.inpaint(im, m.astype(np.uint8) * 255, 7, cv2.INPAINT_NS)   # carries pill grey / divider line
    bgg = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    bg[bgg < 215] = 255                          # never paint dark smears from nearby text
    keep = np.zeros(bgg.shape, bool)
    keep[1214:1234] = True                       # thin divider under the tab icons
    keep[1252:1368] = True                       # playlist pills (light grey)
    bg[~keep] = 255                              # everything else under the marker was white
    g = cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY)
    snap = m & ~pink & (g > 185)
    u8[snap] = bg[snap]
    # isolated specks left on white (tiny components entirely inside the marker area)
    g = cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY)
    n, lab, st, _ = cv2.connectedComponentsWithStats(((g < 236) & m).astype(np.uint8), 8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 60:
            sel = lab == i
            u8[sel] = bg[sel]
    os.makedirs(os.path.join(H, "build", "assets"), exist_ok=True)
    cv2.imwrite(os.path.join(H, "build", "assets", "tiktok_clean.png"), u8)
    print("marker px", int(m.sum()))


if __name__ == "__main__":
    main()
