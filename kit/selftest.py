"""v2 component self-test (no project, no personal media):

  python3 run_project.py --selftest /tmp/studio_v2_test [--res 1080p|4k]

Writes into DIR: 1_map3d.png (MapLibre satellite flyover frame, or the static fallback), 2_depth25d.png
(+ depth map; Depth Anything on CUDA, pseudo depth otherwise), 3_studio.png (all three virtual studios
with a synthetic silhouette + a glass callout), 4_card.png (document_highlight motion card),
5_mix.wav + 5_audio_levels.txt (suspense_thriller genre mix through the real engine mixer), and
0_devanagari.png (caption shaping test).  Every image goes through grade + finish + caption.
"""
import json
import os
import time

import numpy as np


def _save(path, u8):
    import cv2
    cv2.imwrite(path, cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
    return path


def _test_photo(out_dir):
    """A free Commons landscape (network) or a drawn stand-in with clear depth layers."""
    import cv2
    try:
        from kit.media_fetch import wikimedia
        got = wikimedia("Kathmandu Durbar Square temple", os.path.join(out_dir, "media"), 1)
        if got:
            return got[0], "wikimedia"
    except Exception:                                              # noqa: BLE001
        pass
    h, w = 1080, 1920
    yy = np.linspace(0, 1, h)[:, None, None]
    img = (np.array([0.55, 0.70, 0.90]) * (1 - yy) + np.array([0.95, 0.80, 0.60]) * yy) * np.ones((h, w, 3))
    for k, (y0, col) in enumerate(((0.45, (0.35, 0.40, 0.55)), (0.6, (0.25, 0.35, 0.30)), (0.78, (0.15, 0.22, 0.15)))):
        xs = np.arange(w)
        ridge = (y0 + 0.06 * np.sin(xs / (180 - 40 * k) + k) + 0.03 * np.sin(xs / 47.0 + 2 * k)) * h
        mask = np.arange(h)[:, None] > ridge[None, :]
        img[mask] = col
    cv2.circle(img, (1300, 860), 140, (0.55, 0.25, 0.18), -1)
    p = os.path.join(out_dir, "media", "drawn_landscape.png")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cv2.imwrite(p, cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    return p, "drawn"


def _silhouette(W, H):
    """Synthetic presenter (no real person): head + neck + shoulders, soft matte."""
    import cv2
    a = np.zeros((H, W), np.float32)
    k = W / 1920.0
    cv2.ellipse(a, (int(W * 0.5), int(H * 0.36)), (int(120 * k), int(150 * k)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    cv2.rectangle(a, (int(W * 0.5 - 50 * k), int(H * 0.46)), (int(W * 0.5 + 50 * k), int(H * 0.56)), 1.0, -1)
    cv2.ellipse(a, (int(W * 0.5), int(H * 1.02)), (int(420 * k), int(400 * k)), 0, 180, 360, 1.0, -1, cv2.LINE_AA)
    a = cv2.GaussianBlur(a, (0, 0), 1.2 * k)
    fg = np.zeros((H, W, 3), np.float32)
    fg[:] = (0.13, 0.15, 0.2)
    yy = np.arange(H)[:, None]
    skin = (yy < H * 0.56)[..., None] * np.array([0.78, 0.55, 0.45], np.float32)
    fg = np.where(skin > 0, skin, fg)
    fg *= 0.8 + 0.2 * np.linspace(1, 0.6, W, dtype=np.float32)[None, :, None]
    return fg, (a * 255).astype(np.uint8)


def run(out_dir, res="1080p"):
    from kit import doc_kit as D
    from kit import audio_genres as AG
    from kit import plates as PL
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    W, H = D.set_res(res)
    cache = os.path.join(out_dir, "cache")
    report, failed = [], []
    t_all = time.time()

    def finish(img, genre, cap, f=12, strength=1.0):
        AG.grade(img, genre, strength=strength)
        D.doc_finish(img, f)
        if cap:
            D.burn_caption(img, cap, 1.0, D.CAP_Y, 70)
        return D.to_u8(img)

    def step(name, fn):
        t0 = time.time()
        try:
            msg = fn()
            report.append("OK    %-14s %5.1fs  %s" % (name, time.time() - t0, msg))
        except Exception as e:                                     # noqa: BLE001
            import traceback
            traceback.print_exc()
            failed.append(name)
            report.append("FAIL  %-14s %5.1fs  %s" % (name, time.time() - t0, e))
        print(report[-1], flush=True)

    # 0 -- Devanagari shaping
    def t0_():
        img = np.zeros((H, W, 3), np.float32) + 0.12
        D.burn_caption(img, "क्ष त्र ज्ञ द्ध श्री — सिन्जुकु स्टेसन, १८८५", 1.0, 0.45)
        D.burn_caption(img, "उनले के देखे? Shinjuku 新宿", 1.0, 0.65)
        return _save(os.path.join(out_dir, "0_devanagari.png"), D.to_u8(img))
    step("devanagari", t0_)

    # 1 -- 3D map frame
    def t1_():
        from kit import maps_3d as M
        sc = dict(type="map_3d_flyover", dur=5.0, i=1, p=dict(
            style="satellite_3d", place="Kathmandu", kicker="KATHMANDU · NEPAL", label="काठमाडौं दरबार स्क्वायर",
            sub="बसन्तपुर, १७औं शताब्दी", year="1934",
            **{"from": dict(lat=27.70, lng=85.30, zoom=11.0, pitch=25, bearing=-40),
               "to": dict(lat=27.7044, lng=85.3069, zoom=16.2, pitch=60, bearing=15)},
            route=[[85.3240, 27.7172], [85.3150, 27.7100], [85.3069, 27.7044]], distance=True))
        th = AG.THEMES["case_doc"]
        key = PL.key_of("selftest", M.spec(sc, th), W)
        how, path = M.render_plate(sc, th, os.path.join(cache, "maps", key + ".mp4"), key, W, H, os.path.join(cache, "maps"),
                                   times=[4.4])
        img = PL.PlateReader(path, W, H).frame(0)
        _save(os.path.join(out_dir, "1_map3d.png"), finish(img, "case_doc", "काठमाडौंको दरबार क्षेत्र"))
        return "%s -> 1_map3d.png" % how
    step("map_3d", t1_)

    # 2 -- 2.5D depth frame
    def t2_():
        import cv2
        from kit import depth_25d as DZ
        photo, src = _test_photo(out_dir)
        sc = dict(type="scene_25d", dur=5.0, i=3, p=dict(key=photo, move="orbit_left", dof=0.4,
                                                        lower_third=dict(title="काठमाडौं दरबार क्षेत्र", sub="UNESCO · 1979")))
        a = DZ.frame(sc, 0.3, {}, cache, W, H)
        b = DZ.frame(sc, 4.6, {}, cache, W, H)
        d, dsrc = DZ.estimate_depth(photo, cache)
        dv = cv2.applyColorMap((cv2.resize(d, (W // 4, H // 4)) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        fa = finish(a, "warm_story", "")
        fb = finish(b, "warm_story", "पुरानो सहरको कथा", f=13)
        fb[:H // 4, -W // 4:] = cv2.cvtColor(dv, cv2.COLOR_BGR2RGB)
        _save(os.path.join(out_dir, "2_depth25d.png"), fb)
        _save(os.path.join(out_dir, "2_depth25d_start.png"), fa)
        diff = float(np.abs(a - b).mean())
        return "photo %s, depth %s (%s), start/end mean diff %.3f" % (src, dsrc, DZ.depth_backend(), diff)
    step("depth_25d", t2_)

    # 3 -- virtual studio composite (+ glass callout)
    def t3_():
        import cv2
        from kit import virtual_studio as VS
        from kit import motion_gfx as G
        fg, alpha = _silhouette(W, H)
        tiles = []
        for pre, genre in (("library_studio", "warm_story"), ("tech_desk_studio", "japan_life"), ("noir_case_studio", "case_doc")):
            st = VS.Studio(pre, W, H)
            img, _ = st.composite(fg.copy(), alpha, 1.3)
            co = dict(kind="glass", t0=0.0, t1=4.0, side="right",
                      p=dict(kicker="CASE FILE", title="१२ वर्षपछि", sub="प्रहरीले फाइल फेरि खोल्यो", icon="!"))
            fr = G.callout_frames(co, AG.THEMES[genre], cache, W / 1920.0)
            VS.draw_glass_callout(img, co, 1.5, fr, W / 1920.0)
            tiles.append(finish(img, genre, "नमस्ते साथीहरू, आजको कथा", strength=0.45))
        _save(os.path.join(out_dir, "3_studio.png"), tiles[2])
        strip = np.hstack([cv2.resize(t, (W // 3, H // 3), interpolation=cv2.INTER_AREA) for t in tiles])
        _save(os.path.join(out_dir, "3_studio_presets.png"), strip)
        return "3 presets (%s callout panel)" % ("html glass" if PL.have_browser() else "drawn")
    step("studio", t3_)

    # 4 -- motion graphic card
    def t4_():
        from kit import motion_gfx as G
        sc = dict(type="document_highlight", dur=6.0, i=4, p=dict(
            kind="newspaper", masthead="दैनिक समाचार", date="१५ असार २०८१", section="समाचार",
            headline="१२ वर्षपछि पुरानो मुद्दा फेरि खोलियो",
            body=["काठमाडौं — प्रहरीले बुधबार एक पुरानो फाइल फेरि खोलेको छ। सो मुद्दामा नयाँ प्रमाण भेटिएको जनाइएको छ।",
                  "अनुसन्धान टोलीका अनुसार घटनास्थल नजिकै राखिएको क्यामेराको फुटेज अहिलेसम्म कसैले हेरेको थिएन।"],
            highlight="नयाँ प्रमाण भेटिएको", color="yellow", stamp="CASE FILE"))
        th = AG.THEMES["case_doc"]
        key = PL.key_of("selftest", G.spec(sc, th, {}), W)
        if not PL.have_browser():
            img = D.render(G.fallback_scene(sc), 4.0, 96, {})
            how = "doc_kit fallback"
        else:
            how, path = G.render_plate(sc, th, {}, os.path.join(cache, "gfx", key + ".mp4"), key, W, H,
                                       os.path.join(cache, "gfx"), times=[4.2])
            img = PL.PlateReader(path, W, H).frame(0)
        _save(os.path.join(out_dir, "4_card.png"), finish(img, "case_doc", "नयाँ प्रमाण भेटियो"))
        ev = dict(type="evidence_board", dur=6.0, i=5, p=dict(title="CASE FILE · २०६९", items=[
            dict(label="घटनास्थल", note="ठमेल, रात ११:४०"), dict(label="साक्षी", note="चिया पसले"),
            dict(label="प्रमाण", note="CCTV फुटेज"), dict(label="संदिग्ध", note="?")], links=[[0, 1], [1, 2], [2, 3]], focus=[2]))
        if PL.have_browser():
            key2 = PL.key_of("selftest", G.spec(ev, AG.THEMES["suspense_thriller"], {}), W)
            _h, p2 = G.render_plate(ev, AG.THEMES["suspense_thriller"], {}, os.path.join(cache, "gfx", key2 + ".mp4"), key2,
                                    W, H, os.path.join(cache, "gfx"), times=[5.2])
            _save(os.path.join(out_dir, "4_card_evidence.png"),
                  finish(PL.PlateReader(p2, W, H).frame(0), "suspense_thriller", "सबै धागो एउटै ठाउँमा"))
        return how
    step("motion_card", t4_)

    # 5 -- genre audio mix through the real engine mixer
    def t5_():
        from kit import engine as E
        from kit.raster import FFMPEG
        import subprocess
        voice = os.path.join(out_dir, "5_voice.wav")
        made = False
        try:
            import asyncio
            import edge_tts
            txt = ("आजको कथा बाह्र वर्ष पुरानो हो। एक रात, ठमेलको एउटा गल्लीमा, सबै कुरा बदलियो। "
                   "प्रहरीले फाइल बन्द गर्यो, तर एउटा प्रमाण कसैले हेरेन।")
            mp3 = voice.replace(".wav", ".mp3")
            asyncio.run(edge_tts.Communicate(txt, "ne-NP-SagarNeural", rate="+5%").save(mp3))
            subprocess.run([FFMPEG, "-v", "error", "-y", "-i", mp3, "-af", "apad=pad_dur=2.5", "-ar", "48000", "-ac", "2",
                            voice], check=True)
            os.remove(mp3)
            made = True
        except Exception as e:                                     # noqa: BLE001
            print("  (edge-tts unavailable: %s) -> synthetic voice" % str(e)[:80])
        if not made:
            sr = 48000
            t = np.arange(int(14 * sr)) / sr
            env = ((np.sin(2 * np.pi * 0.35 * t) > -0.2) * (0.5 + 0.5 * np.sin(2 * np.pi * 4.2 * t)) ** 2)
            f0 = 120 + 20 * np.sin(2 * np.pi * 0.7 * t)
            x = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 12)) * env * 0.2
            from scipy.io import wavfile
            wavfile.write(voice, sr, np.stack([x, x], 1).astype(np.float32))
        E.CFG.clear()
        E.CFG.update(E._merge(E.DEFAULTS, dict(genre="suspense_thriller", slug="selftest")))
        E.CFG["xfade"] = 0.45
        dur = E.probe_dur(voice)
        n = int(dur * E.FPS)
        x16 = E.load_pcm(voice, ch=1, sr=16000)[:, 0]
        segs = [tuple(s) for s in E.AL.vad(x16, 16000)]
        sc = [dict(type="map_3d_flyover", i=0, f0=0, f1=n // 3, dur=n / 3 / E.FPS, p=dict(to=dict(lat=27.71, lng=85.31)),
                   cues={}),
              dict(type="evidence_board", i=1, f0=n // 3, f1=2 * n // 3, dur=n / 3 / E.FPS,
                   p=dict(items=[dict(label="a"), dict(label="b"), dict(label="c")], links=[[0, 1], [1, 2]]), cues={}),
              dict(type="dossier_card", i=2, f0=2 * n // 3, f1=n, dur=n / 3 / E.FPS,
                   p=dict(title="X", fields=[["नाम", "?"], ["उमेर", "३४"]], stamp="CONFIDENTIAL"), cues={})]
        mid = dict(role="middle", name="middle", src=voice, t_in=0.0, n=n, segs=segs, scenes=sc, caps=[], g0=0)
        TL = dict(parts=[mid], total=n, xfs=[], genre="suspense_thriller")

        class _P:
            build = out_dir
        mix = E.build_mix(_P, TL, {})
        os.replace(mix, os.path.join(out_dir, "5_mix.wav"))
        os.replace(os.path.join(out_dir, "audio_levels.txt"), os.path.join(out_dir, "5_audio_levels.txt"))
        for f in ("mix_pre.wav",):
            if os.path.exists(os.path.join(out_dir, f)):
                os.remove(os.path.join(out_dir, f))
        L, TP = AG.measure(os.path.join(out_dir, "5_mix.wav"))
        return "%.1f LUFS, %.1f dBTP, %s voice, %.1fs" % (L, TP, "edge-tts" if made else "synthetic", dur)
    step("genre_mix", t5_)

    # 6 -- v2.1: 2.5D SVG scene (English + Japanese) + word-by-word karaoke caption
    def t6_():
        from kit import karaoke as KA
        from kit import lang as LG
        from kit import svg_scenes as SV
        keep = (PL.FONT_STACK, PL.EXTRA_CSS)
        LG.apply("en")
        KA.configure({"size": 62})
        th = dict(AG.THEMES["suspense_thriller"], bg0="#070B14", accent="#00E676", alert="#EF4444", gold="#F59E0B")
        sc = dict(type="dokkai_shikashi_highlight", dur=8.0, i=6, p={}, cues={"swipe": 2.0, "trap": 3.4, "true": 5.0})
        if PL.have_browser():
            key = PL.key_of("selftest", SV.spec(sc, th), W)
            _h, path = SV.render_plate(sc, th, {}, os.path.join(cache, "plates", key + ".mp4"), key, W, H,
                                       os.path.join(cache, "plates"), times=[6.2])
            img = PL.PlateReader(path, W, H).frame(0)
            how = "chromium svg"
        else:
            img = D.render(SV.fallback_scene(sc), 6.2, 148, {})
            how = "doc_kit fallback"
        AG.grade(img, "suspense_thriller", strength=0.45)
        D.doc_finish(img, 12, grain=0.014, strength=0.55)
        u8 = D.to_u8(img)
        cap = dict(text="The author's TRUE opinion comes", t0=5.6, t1=7.6,
                   words=[["The", 5.6, 5.75], ["author's", 5.75, 6.1], ["TRUE", 6.1, 6.4], ["opinion", 6.4, 6.8], ["comes", 6.8, 7.1]])
        KA.burn(u8, cap, 6.2)
        LG.LANG["v"] = "ne"
        PL.FONT_STACK, PL.EXTRA_CSS = keep                         # leave the process as it was
        _save(os.path.join(out_dir, "6_svg_karaoke.png"), u8)
        return "%s + karaoke (latin %s, jp %s)" % (how, os.path.basename(LG.ttf("latin")[0]), os.path.basename(LG.ttf("jp")[0]))
    step("svg_karaoke", t6_)

    txt = "\n".join(report) + "\n%d/%d OK in %.0fs (%dx%d)\n" % (len(report) - len(failed), len(report),
                                                                  time.time() - t_all, W, H)
    open(os.path.join(out_dir, "selftest.txt"), "w").write(txt)
    print("\n" + txt)
    json.dump(dict(failed=failed), open(os.path.join(out_dir, "selftest.json"), "w"))
    return 1 if failed else 0
