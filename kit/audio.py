"""Procedural sound effects (numpy only) + mixing helpers.  48 kHz."""
import numpy as np
from scipy import signal

SR = 48000


def _t(dur):
    return np.arange(int(dur * SR)) / SR


def bandpass(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def lowpass(x, f, order=2):
    sos = signal.butter(order, f, btype="low", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def highpass(x, f, order=2):
    sos = signal.butter(order, f, btype="high", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def smooth_env(n, rate_hz, rng, lo=0.2, hi=1.0):
    k = max(4, int(n / SR * rate_hz) + 4)
    pts = rng.uniform(lo, hi, k)
    xs = np.linspace(0, n, k)
    return np.interp(np.arange(n), xs, pts)


def crowd_murmur(dur, seed=1, agitation=None):
    """Street-crowd babble: band-limited noise + pitch-jittered formant voices."""
    rng = np.random.RandomState(seed)
    n = int(dur * SR)
    out = np.zeros((n, 2))
    for ch in range(2):
        base = bandpass(rng.normal(0, 1, n), 250, 2600) * smooth_env(n, 3.0, rng, 0.5, 1.0)
        voices = np.zeros(n)
        for v in range(14):
            f0 = rng.uniform(95, 240)
            vib = 1 + 0.06 * np.sin(2 * np.pi * rng.uniform(2, 5) * _t(dur)) \
                + 0.04 * smooth_env(n, 4, rng, -1, 1)
            ph = 2 * np.pi * np.cumsum(f0 * vib) / SR
            saw = 2 * ((ph / (2 * np.pi)) % 1) - 1
            syll = smooth_env(n, rng.uniform(4, 7), rng, 0, 1) ** 3
            fmt = bandpass(saw, rng.uniform(400, 700), rng.uniform(1100, 2200))
            voices += fmt * syll * rng.uniform(0.3, 1)
        out[:, ch] = 0.5 * base / (np.abs(base).max() + 1e-9) + voices / (np.abs(voices).max() + 1e-9)
    if agitation is not None:
        out *= agitation[:n, None]
    return out / (np.abs(out).max() + 1e-9)


def whoosh(dur=0.5, seed=2, up=True, lo=300, hi=5000):
    rng = np.random.RandomState(seed)
    n = int(dur * SR)
    x = rng.normal(0, 1, n)
    t = np.linspace(0, 1, n)
    env = (t ** 2 if up else (1 - t) ** 1.5) * np.sin(np.pi * np.clip(t, 0, 1)) ** 0.5
    # sweeping band: process in blocks
    y = np.zeros(n)
    blk = 1024
    for i in range(0, n, blk):
        u = i / n if up else 1 - i / n
        fc = lo + (hi - lo) * u ** 1.5
        sos = signal.butter(2, [max(80, fc * 0.6), min(SR / 2 - 100, fc * 1.6)], "band", fs=SR,
                            output="sos")
        y[i:i + blk] = signal.sosfilt(sos, x[i:i + blk])
    y = y * env
    y = np.stack([y, np.roll(y, 37)], 1)
    return y / (np.abs(y).max() + 1e-9)


def reverb_ir(dur=1.6, seed=4, decay=3.2):
    rng = np.random.RandomState(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    ir = rng.normal(0, 1, (n, 2)) * np.exp(-decay * t)[:, None]
    ir = lowpass(ir.T, 4500).T
    ir[0] = 1
    return ir / np.abs(ir).sum(0) * 6


def boom(seed=3):
    """Sudden dramatic hit: sharp crack + bass boom with pitch drop + tail."""
    rng = np.random.RandomState(seed)
    dur = 2.6
    t = _t(dur)
    n = len(t)
    crack = highpass(rng.normal(0, 1, n), 1800) * np.exp(-t / 0.012)
    f = 34 + 52 * np.exp(-t / 0.09)
    ph = 2 * np.pi * np.cumsum(f) / SR
    bass = np.sin(ph) * np.exp(-t / 0.55) * np.minimum(1, t / 0.004)
    sub = np.sin(2 * np.pi * 28 * t) * np.exp(-t / 0.9) * 0.5 * np.minimum(1, t / 0.02)
    body = lowpass(rng.normal(0, 1, n), 380) * np.exp(-t / 0.25) * 1.4
    dry = 0.9 * crack + 1.0 * bass + sub + body
    dry = np.tanh(dry * 1.4)
    wet = np.stack([signal.fftconvolve(dry, reverb_ir(seed=seed)[:, c])[:n] for c in range(2)], 1)
    y = np.stack([dry, dry], 1) * 0.75 + wet * 0.5
    return y / (np.abs(y).max() + 1e-9)


def shock_sting(seed=5):
    """Dissonant string-like cluster that swells fast and decays."""
    rng = np.random.RandomState(seed)
    dur = 2.2
    t = _t(dur)
    notes = [220.0, 233.08, 329.63, 349.23, 466.16]
    y = np.zeros(len(t))
    for i, f in enumerate(notes):
        for det in (-0.3, 0.0, 0.35):
            ph = 2 * np.pi * np.cumsum(f * (1 + det / 100) * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t))) / SR
            y += (2 * ((ph / (2 * np.pi)) % 1) - 1) * (0.6 if i else 1)
    y = lowpass(y, 2600)
    env = np.minimum(1, t / 0.06) * np.exp(-t / 0.8) * (1 + 0.25 * np.sin(2 * np.pi * 7 * t))
    y = y * env
    wet = np.stack([signal.fftconvolve(y, reverb_ir(2.0, seed + 1, 2.2)[:, c])[:len(t)]
                    for c in range(2)], 1)
    out = np.stack([y, y], 1) * 0.6 + wet * 0.6
    return out / (np.abs(out).max() + 1e-9)


def chime(f0=392.0, dur=3.2, seed=6):
    """Somber bell: inharmonic partials, long decay."""
    t = _t(dur)
    parts = [(1.0, 1.0, 2.4), (2.0, 0.5, 1.5), (2.76, 0.35, 1.1), (5.40, 0.2, 0.6),
             (8.93, 0.1, 0.35), (0.5, 0.25, 2.8)]
    y = np.zeros(len(t))
    for r, a, d in parts:
        y += a * np.sin(2 * np.pi * f0 * r * t + r) * np.exp(-t / d)
    y *= np.minimum(1, t / 0.003)
    wet = np.stack([signal.fftconvolve(y, reverb_ir(2.4, seed, 1.8)[:, c])[:len(t)]
                    for c in range(2)], 1)
    out = np.stack([y, y], 1) * 0.7 + wet * 0.5
    return out / (np.abs(out).max() + 1e-9)


def wind(dur, seed=7):
    rng = np.random.RandomState(seed)
    n = int(dur * SR)
    x = rng.normal(0, 1, (n, 2))
    y = lowpass(x.T, 700).T * smooth_env(n, 1.2, rng, 0.3, 1.0)[:, None]
    y += bandpass(x[:, ::-1].T, 1200, 2600).T * 0.15 * smooth_env(n, 2.0, rng, 0, 1)[:, None]
    return y / (np.abs(y).max() + 1e-9)


def place(bus, clip, t0, gain=1.0):
    i = int(t0 * SR)
    if i >= len(bus):
        return
    if i < 0:
        clip = clip[-i:]
        i = 0
    n = min(len(clip), len(bus) - i)
    bus[i:i + n] += clip[:n] * gain


def env_follow(x, win=0.05):
    m = x if x.ndim == 1 else np.abs(x).max(1)
    k = int(win * SR)
    e = np.convolve(np.abs(m), np.ones(k) / k, mode="same")
    return e / (e.max() + 1e-9)
