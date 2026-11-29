"""Hand-inked cartoon-cel animation kit.

Every visible line is a filled, variable-width polygon produced by `ink()`.
No SVG strokes are used anywhere.
"""
from .palette import *          # noqa
from .ink import (ink, blob, shape, seed_for, at_scale, catmull_rom, ctx,
                  poly_path, fmt_pts, Mat)  # noqa
from .marks import ticks, dots, dash_rows, cracks  # noqa
from .anatomy import fingers, hand, teeth, mouth, eyes_with_lid, jaw_drop_warp, brow  # noqa
