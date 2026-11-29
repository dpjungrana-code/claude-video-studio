"""IMG_2857.JPG (300x300 flat-colour logo) -> build/assets/logo_hd.png (1200x1200 RGBA, crisp).
Each flat colour (dark grey, green) gets a soft membership map from the 300 px JPEG, is
upscaled 4x with Lanczos, smoothed, and re-thresholded with a 1.5 px anti-aliased edge.
White stays transparent (the card behind it is drawn by the renderer).  Original untouched."""
import os
import cv2
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
S = 4
DARK = np.array([56, 56, 56], float)        # BGR
GREEN = np.array([62, 179, 84], float)


def member(im, col):
    d = np.linalg.norm(im.astype(float) - col, axis=2)
    dw = np.linalg.norm(im.astype(float) - 255.0, axis=2)
    return np.clip(dw / (d + dw + 1e-6), 0, 1).astype(np.float32)   # 1 = colour, 0 = white


def crisp(m):
    up = cv2.resize(m, None, fx=S, fy=S, interpolation=cv2.INTER_LANCZOS4)
    up = cv2.GaussianBlur(up, (0, 0), 1.6)
    return np.clip((up - 0.5) * 3.2 + 0.5, 0, 1)      # ~1.5 px AA edge at 1200 px


def main():
    im = cv2.imread(os.path.join(H, "IMG_2857.JPG"))
    gd = member(im, DARK)
    gg = member(im, GREEN)
    a_d, a_g = crisp(gd * (gd > gg)), crisp(gg * (gg >= gd))
    rgb = np.zeros(a_d.shape + (3,), np.float32)
    a = np.clip(a_d + a_g, 0, 1)
    rgb += a_d[..., None] * DARK + a_g[..., None] * GREEN
    rgb = rgb / np.maximum(a, 1e-6)[..., None]
    out = np.dstack([np.clip(rgb, 0, 255), a * 255]).astype(np.uint8)
    os.makedirs(os.path.join(H, "build", "assets"), exist_ok=True)
    cv2.imwrite(os.path.join(H, "build", "assets", "logo_hd.png"), out)
    print(out.shape)


if __name__ == "__main__":
    main()
