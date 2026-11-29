"""Output formats, frame rate and world units.

World units: the frame is always 1920 world units tall, so characters and sets
keep the same proportions in both formats; 16:9 simply sees more set left and
right.  VIEW converts world units -> output pixels (1.0 for shorts, 0.5625 for
youtube).  Line widths are always given in output pixels (see kit.ink.at_scale).
"""
import os

KIT_VERSION = "2"          # bump to invalidate every cached sprite in assets/

FORMATS = {
    # caption: centre y (fraction of H), max width (fraction of W), font px, words/chunk
    "shorts": dict(W=1080, H=1920, cap_y=0.805, cap_maxw=0.80, cap_size=104, cap_words=(1, 3),
                   cut_every=2.4),
    "youtube": dict(W=1920, H=1080, cap_y=0.875, cap_maxw=0.70, cap_size=70, cap_words=(2, 5),
                    cut_every=4.8),
}


# Video encoders.  Measured on this Mac (240 grainy 1080x1920 frames): libx264 medium costs
# 0.45 s CPU/frame (a third of the whole render budget); h264_videotoolbox (Intel Quick Sync)
# costs ~0.03 s and at 30 Mb/s matches x264-veryfast CRF 20 quality (SSIM 0.975 vs 0.974).
# "vt" is the default; "x264" (CRF 20, medium) is the archival/smallest-file option.
ENCODERS = {
    "vt": ["-c:v", "h264_videotoolbox", "-b:v", "{rate}", "-maxrate", "{peak}", "-bufsize", "{peak}",
           "-profile:v", "high", "-allow_sw", "1", "-pix_fmt", "yuv420p"],
    "x264": ["-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p"],
}
VT_RATE = {"final": 30, "draft": 8}         # Mb/s


class Cfg:
    FPS = 24
    POSE_STEP = 2            # character poses animate on twos

    def __init__(self, name="shorts"):
        self.set(name)

    def set(self, name):
        f = FORMATS[name]
        self.name = name
        self.W, self.H = f["W"], f["H"]
        self.VIEW = self.H / 1920.0
        self.WW = self.W / self.VIEW          # world width visible at zoom 1
        self.cap = f
        return self


CFG = Cfg(os.environ.get("CV_FORMAT", "shorts"))


def set_format(name):
    os.environ["CV_FORMAT"] = name            # inherited by worker processes
    return CFG.set(name)
