"""v2 broadcast motion graphics: HTML5 + SVG + CSS/Canvas pages rendered frame-exact by
headless Chromium (Playwright), cached as plates by content hash.

Every page defines a deterministic `seek(t)` (no CSS animations, no wall clock): positions,
blur, masks and counters are computed from t with cubic-bezier easing, so frame k is always
the same picture.  Timing ("schedule") is computed here in Python and shared by the page and
the SFX cues, so sounds land exactly on the visual hits.  Text is shaped by Chrome (HarfBuzz)
in Noto Sans Devanagari / Kohinoor; the typewriter splits by grapheme cluster (Intl.Segmenter)
so conjuncts (क्ष त्र ज्ञ द्ध) never break.

Scene types (scene p, see CLAUDE.md for the full schema):
  evidence_board     cork / dark board, pinned photos + notes, animated red strings, spotlight zoom
  document_highlight paper / newspaper / official doc, 3D tilt, marker swipe or red circle on a phrase
  dossier_card       subject / case profile, typewriter fields, photo frame, CONFIDENTIAL stamp
  timeline_3d        perspective track, glowing date nodes, event pop-ups, camera scroll
  stat_kinetic       rolling odometer number + animated bars / line / comparison meters
  split_compare      sliding divider: Before vs After, Myth vs Reality, Japan vs Nepal
  quote_cinema       cinematic quote reveal, dust particles, accent bar
  chapter_title      chapter opener: kinetic mask reveal, light sweep (bass hit)
  checklist_pro      animated checklist, check-stamp physics, progress bar
  (map_3d_flyover -> kit.maps_3d, scene_25d -> kit.depth_25d)
Also: callout_frames() -> RGBA glass panels for the A-roll (kit.virtual_studio composites them).

Without Playwright / Chromium every type falls back to a v1 doc_kit card (never crashes).
"""
import json
import os
import time

from . import plates as PL

VERSION = "gfx4"
TYPES = ("evidence_board", "document_highlight", "dossier_card", "timeline_3d", "stat_kinetic", "split_compare",
         "quote_cinema", "chapter_title", "checklist_pro")
DEVA_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")

BASE = r"""<!doctype html><html><head><meta charset="utf-8">
<style>
__GF__
__FACES__
:root{__VARS__}
*{box-sizing:border-box}
html,body{margin:0;width:1920px;height:1080px;overflow:hidden;background:__BODYBG__;color:var(--text);
  font-family:__FONT__;-webkit-font-smoothing:antialiased;text-rendering:geometricPrecision}
.abs{position:absolute}
.stage{position:absolute;inset:0;overflow:hidden}
.vig{position:absolute;inset:0;pointer-events:none;background:radial-gradient(ellipse 80% 75% at 50% 45%,rgba(0,0,0,0) 50%,rgba(0,0,0,.55) 100%)}
.tex{background-image:url(__NOISE__);background-size:256px 256px}
.mono{font-family:'JetBrains Mono',ui-monospace,Menlo,monospace}
.serif{font-family:'Playfair Display',Georgia,serif}
__CSS__
</style></head><body>
<svg width="0" height="0" style="position:absolute">
 <filter id="grain"><feTurbulence type="fractalNoise" baseFrequency="0.85" numOctaves="3" stitchTiles="stitch"/><feColorMatrix type="saturate" values="0"/></filter>
 <filter id="rough"><feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="2" seed="4"/><feDisplacementMap in="SourceGraphic" scale="7"/></filter>
 <filter id="ink"><feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="9" result="n"/><feComponentTransfer in="n" result="m"><feFuncA type="discrete" tableValues="0 1 1 1 1 1 0 1"/></feComponentTransfer><feComposite in="SourceGraphic" in2="m" operator="in"/></filter>
</svg>
<div class="stage" id="stage">__BODY__</div>
<script>
const D=__DATA__; const p=D.p, S=D.s, T=D.T;
const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x)), lerp=(a,b,u)=>a+(b-a)*u;
function bezier(x1,y1,x2,y2){const cx=3*x1,bx=3*(x2-x1)-cx,ax=1-cx-bx,cy=3*y1,by=3*(y2-y1)-cy,ay=1-cy-by;
  const sx=t=>((ax*t+bx)*t+cx)*t, sy=t=>((ay*t+by)*t+cy)*t, ds=t=>(3*ax*t+2*bx)*t+cx;
  return u=>{if(u<=0)return 0;if(u>=1)return 1;let t=u;for(let i=0;i<10;i++){const d=sx(t)-u;if(Math.abs(d)<1e-6)break;const q=ds(t);if(Math.abs(q)<1e-6)break;t-=d/q}
    t=clamp(t);return sy(t)}}
const E={out:bezier(.16,1,.3,1),inout:bezier(.65,0,.35,1),in:bezier(.55,0,1,.45),back:bezier(.34,1.56,.64,1),
  soft:bezier(.25,.1,.25,1),snap:bezier(.2,.9,.1,1),slam:bezier(.5,0,.75,0)};
const P=(t,t0,d,e='out')=>E[e](clamp((t-t0)/Math.max(d,1e-4)));
const V=(t,t0,d,e='out')=>Math.abs(P(t,t0,d,e)-P(t-1/24,t0,d,e))*24;
const $=id=>document.getElementById(id);
function rng(seed){let s=(seed*2654435761)>>>0||1;return ()=>{s^=s<<13;s>>>=0;s^=s>>>17;s^=s<<5;s>>>=0;return (s%1000003)/1000003}}
const SEG=(typeof Intl!=='undefined'&&Intl.Segmenter)?new Intl.Segmenter('ne',{granularity:'grapheme'}):null;
const graph=s=>SEG?Array.from(SEG.segment(String(s)),x=>x.segment):Array.from(String(s));
function css(el,o){for(const k in o)el.style[k]=o[k]}
function mblur(el,v,k=1.6,cap=14){el.style.filter=v>0.05?`blur(${Math.min(cap,v*k).toFixed(2)}px)`:'none'}
function dust(cv,t,n,seed,col,op){const g=cv.getContext('2d');g.clearRect(0,0,cv.width,cv.height);const r=rng(seed);
  for(let i=0;i<n;i++){const x0=r()*1920,y0=r()*1080,vx=(r()-.5)*28,vy=-(4+r()*14),s=1+r()*3.2,ph=r()*6.3;
    const x=((x0+vx*t)%1920+1920)%1920,y=((y0+vy*t)%1080+1080)%1080;const a=op*(0.55+0.45*Math.sin(t*1.3+ph));
    const gr=g.createRadialGradient(x,y,0,x,y,s*3);gr.addColorStop(0,`rgba(${col},${a})`);gr.addColorStop(1,`rgba(${col},0)`);
    g.fillStyle=gr;g.beginPath();g.arc(x,y,s*3,0,6.283);g.fill()}}
function digits(s){return D.deva?String(s).replace(/[0-9]/g,d=>'०१२३४५६७८९'[d]):String(s)}
__JS__
const FACES=['400 40px "Doc Deva"','700 40px "Doc Deva"','800 40px "Doc Deva"','800 40px "Noto Sans Devanagari"',
  '700 40px Inter','700 40px "JetBrains Mono"','700 40px "Playfair Display"'];
async function boot(){try{
  const tm=ms=>new Promise(r=>setTimeout(r,ms));
  await Promise.race([Promise.all(FACES.map(f=>document.fonts.load(f,'कखग Aa 0').catch(()=>0))),tm(8000)]);
  await Promise.race([document.fonts.ready,tm(4000)]);
  await Promise.all([...document.images].map(i=>i.decode().catch(()=>0)));
  if(window.setup)setup(); seek(0); window.__ready=true}catch(e){window.__failed=String(e)}}
window.addEventListener('load',()=>setTimeout(boot,60));
setTimeout(()=>{if(!window.__ready){try{if(window.setup)setup();seek(0)}catch(e){};window.__ready=true}},20000);
</script></body></html>"""


_NOISE = {}


def noise_uri():
    """256x256 RGBA noise tile (dark specks, alpha 0-40) as a data URI: paper / cork / felt grain
    at the cost of a normal-blended image layer (SVG feTurbulence re-rasterises every frame)."""
    if "u" not in _NOISE:
        import base64
        import cv2
        import numpy as np
        rng = np.random.RandomState(13)
        a = cv2.GaussianBlur(rng.rand(256, 256).astype(np.float32), (0, 0), 0.7)
        a = np.clip((a - a.min()) / (np.ptp(a) + 1e-6) * 46, 0, 46).astype(np.uint8)
        im = np.dstack([np.full((256, 256), 30, np.uint8)] * 3 + [a])
        ok, buf = cv2.imencode(".png", im)
        _NOISE["u"] = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()
    return _NOISE["u"]


def _vars(th):
    m = dict(bg0=th["bg0"], bg1=th["bg1"], panel=th["panel"], text=th["text"], dim=th["dim"], acc=th["accent"],
             acc2=th["accent2"], hl=th["hl"], paper=th["paper"], glass=th["glass"])
    return "".join("--%s:%s;" % kv for kv in m.items())


def _esc(s):
    return (str(s if s is not None else "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def _lines(v):
    if v is None:
        return []
    return [v] if isinstance(v, str) else list(v)


# ====================================================================== templates
# each: (p, T, img) -> (body, css, js, schedule).  img(ref) -> file:// URL or "".
def t_evidence_board(p, T, img):
    items = p.get("items") or [{"label": "?"}]
    n = len(items)
    cols = 3 if n > 4 else max(1, min(n, 3))
    pos = []
    for k, it in enumerate(items):
        if "x" in it and "y" in it:
            pos.append((float(it["x"]), float(it["y"])))
        else:
            r, c = divmod(k, cols)
            rows = (n + cols - 1) // cols
            pos.append((0.20 + 0.60 * (c + 0.5) / cols + (0.03 if r % 2 else -0.02), 0.18 + 0.58 * (r + 0.5) / rows))
    links = [l for l in (p.get("links") or [[k, k + 1] for k in range(n - 1)]) if max(l) < n]
    s = dict(items=[0.25 + k * min(0.45, 0.4 * T / max(n, 1)) for k in range(n)])
    s["links"] = [max(s["items"][-1] + 0.2, 0.42 * T) + k * min(0.55, 0.28 * T / max(1, len(links))) for k in range(len(links))]
    focus = p.get("focus") if p.get("focus") is not None else [links[-1][1] if links else n - 1]
    focus = [f for f in ([focus] if isinstance(focus, int) else focus) if 0 <= f < n]
    s["focus"] = [max(0.55 * T, (s["links"][-1] + 0.3) if s["links"] else 0) + k * 0.9 for k in range(len(focus))]
    s["focus_ids"] = focus
    s["pos"] = pos
    body = ['<div id="board" class="abs board %s">' % ("dark" if p.get("board") == "dark" else "cork"),
            '<div class="frame"></div><svg id="strings" class="abs" width="1920" height="1080"></svg>']
    for k, it in enumerate(items):
        x, y = pos[k]
        u = img(it.get("key") or it.get("img"), k)
        rot = it.get("rot", [-4, 3, -2, 5, -3, 2][k % 6])
        if u:
            inner = '<div class="ph"><img src="%s"></div><div class="cap">%s</div>' % (u, _esc(it.get("label", "")))
            cls = "polaroid"
        else:
            inner = '<div class="note-t">%s</div><div class="note-s">%s</div>' % (_esc(it.get("label", "")),
                                                                                 _esc(it.get("note", "")))
            cls = "note"
        body.append('<div class="abs item %s" id="it%d" data-rot="%s" style="left:%dpx;top:%dpx">%s<div class="pinh"></div></div>'
                    % (cls, k, rot, int(x * 1920), int(y * 1080), inner))
    body.append('</div><div id="spot" class="abs spot"></div>')
    if p.get("title"):
        body.append('<div class="abs tag" id="tag"><span>%s</span></div>' % _esc(p["title"]))
    body.append('<div class="vig"></div>')
    css = """
.board{inset:0;transform-origin:50% 45%}
.board.cork{background:radial-gradient(ellipse at 50% 40%,#8a6240,#5b3d24 70%,#3a2616)}
.board.dark{background:radial-gradient(ellipse at 50% 40%,#2a3038,#171b21 70%,#0c0f13)}
.board:before{content:"";position:absolute;inset:0;opacity:.9;background-image:url(__NOISE__);background-size:256px 256px}
.frame{position:absolute;inset:0;border:26px solid #2b1c12;box-shadow:inset 0 0 80px rgba(0,0,0,.7)}
.board.dark .frame{border-color:#0b0d10}
.item{transform-origin:50% 0;will-change:transform}
.polaroid{background:#f4efe6;padding:14px 14px 0;width:330px;box-shadow:0 18px 36px rgba(0,0,0,.55);margin-left:-165px}
.polaroid .ph{width:302px;height:226px;overflow:hidden;background:#222}
.polaroid img{width:100%;height:100%;object-fit:cover;filter:grayscale(.25) contrast(1.08) sepia(.12)}
.polaroid .cap{color:#1d1712;font-weight:700;font-size:28px;padding:10px 4px 14px;text-align:center;line-height:1.2}
.note{width:300px;min-height:180px;margin-left:-150px;background:linear-gradient(#f6e27a,#efd45e);color:#2a2112;padding:28px 24px 20px;
  box-shadow:0 14px 30px rgba(0,0,0,.5)}
.board.dark .note{background:linear-gradient(#e9e3d6,#d8d0c0)}
.note-t{font-weight:800;font-size:34px;line-height:1.15}.note-s{font-size:24px;margin-top:10px;font-weight:600;opacity:.8}
.pinh{position:absolute;left:50%;top:-10px;width:30px;height:30px;margin-left:-15px;border-radius:50%;
  background:radial-gradient(circle at 35% 30%,#ff9a8a,#c8272d 45%,#5c0d10);box-shadow:3px 6px 8px rgba(0,0,0,.6)}
.spot{inset:0;pointer-events:none}
.tag{left:70px;top:58px;padding:12px 26px;background:var(--acc);color:#fff;font-weight:800;font-size:34px;letter-spacing:.14em;
  text-transform:uppercase;box-shadow:0 10px 30px rgba(0,0,0,.5)}
"""
    js = """
let anchors=[];
function setup(){ anchors=S.pos.map(([x,y])=>[x*1920,y*1080]);
  const sv=$('strings'); let h='';
  (p.links||[]).forEach(()=>{});
  D.links.forEach((l,k)=>{const [a,b]=[anchors[l[0]],anchors[l[1]]];const mx=(a[0]+b[0])/2,my=(a[1]+b[1])/2+60+Math.abs(a[0]-b[0])*0.06;
    h+=`<path id="ln${k}" d="M${a[0]},${a[1]} Q${mx},${my} ${b[0]},${b[1]}" fill="none" stroke="#c8272d" stroke-width="5" stroke-linecap="round" style="filter:drop-shadow(2px 6px 3px rgba(0,0,0,.55))"/>`});
  sv.innerHTML=h; D.links.forEach((l,k)=>{const e=$('ln'+k);const L=e.getTotalLength();e.style.strokeDasharray=L;e.dataset.L=L});
}
function seek(t){
  D.items.forEach((it,k)=>{const e=$('it'+k);const u=P(t,S.items[k],0.5,'back');const rot=+e.dataset.rot;
    e.style.opacity=clamp((t-S.items[k])*6);e.style.transform=`translateY(${(1-u)*-120}px) rotate(${rot+(1-u)*14}deg) scale(${0.9+0.1*u})`;
    mblur(e,V(t,S.items[k],0.5,'back')*0.9)});
  D.links.forEach((l,k)=>{const e=$('ln'+k);const u=P(t,S.links[k],0.55,'inout');e.style.strokeDashoffset=(+e.dataset.L)*(1-u);e.style.opacity=u>0?1:0});
  // camera: overview -> each focus item -> slight pull back
  let cx=960,cy=486,z=1.0;
  S.focus.forEach((t0,k)=>{const u=P(t,t0,0.85,'inout');const a=anchors[S.focus_ids[k]];
    cx=lerp(cx,a[0],u);cy=lerp(cy,a[1]+120,u);z=lerp(z,1.42,u)});
  const drift=0.012*Math.sin(t*0.5);
  $('board').style.transform=`translate(${960-cx*z}px,${486-cy*z}px) scale(${z+drift})`;
  $('board').style.transformOrigin='0 0';
  const f=S.focus.length?P(t,S.focus[0],0.85,'inout'):0;
  $('spot').style.background=`radial-gradient(circle 520px at 960px 520px,rgba(0,0,0,0) 35%,rgba(0,0,0,${0.62*f}) 100%)`;
  if($('tag')){const u=P(t,0.05,0.6,'out');$('tag').style.transform=`translateX(${(1-u)*-500}px)`}
}
"""
    data = dict(items=items, links=links)
    cues = [(x + 0.18, "pin") for x in s["items"]] + [(x, "string") for x in s["links"]] + \
           [(x + 0.4, "reveal") for x in s["focus"][:1]]
    return body, css, js, s, data, cues


def t_document_highlight(p, T, img):
    kind = p.get("kind", "newspaper")
    col = {"yellow": "var(--hl)", "red": "#e4473f", "green": "#62d26f"}.get(p.get("color", "yellow"), p.get("color"))
    mode = p.get("mode", "marker")
    hl = p.get("highlight") or ""
    s = dict(tilt=0.0, hl=max(0.9, p.get("hl_at", 0.38) * T), stamp=p.get("stamp_at", 0.70) * T)
    u = img(p.get("key") or p.get("img"), 0)
    if u and p.get("box"):                                       # real scan + box (fractions)
        bx = p["box"]
        doc = ('<div class="scan" id="doc"><img src="%s"><div class="box" id="hlb" style="left:%.2f%%;top:%.2f%%;width:%.2f%%;'
               'height:%.2f%%"></div></div>' % (u, bx[0] * 100, bx[1] * 100, bx[2] * 100, bx[3] * 100))
    else:
        paras = []
        for para in _lines(p.get("body")) or [hl]:
            e = _esc(para)
            if hl and _esc(hl) in e:
                e = e.replace(_esc(hl), '<span class="hl" id="hlb">%s</span>' % _esc(hl), 1)
            paras.append("<p>%s</p>" % e)
        mast = '<div class="mast serif">%s</div><div class="dl"><span>%s</span><span>%s</span></div>' % (
            _esc(p.get("masthead", "THE DAILY RECORD" if kind == "newspaper" else "")), _esc(p.get("date", "")),
            _esc(p.get("section", ""))) if kind == "newspaper" else (
            '<div class="ofh"><div class="seal">%s</div><div><div class="org">%s</div><div class="ref mono">%s</div></div></div>'
            % (_esc(p.get("seal", "★")), _esc(p.get("masthead", "OFFICIAL RECORD")), _esc(p.get("date", ""))))
        doc = ('<div class="paper %s" id="doc">%s<h1>%s</h1><div class="cols">%s</div></div>'
               % (kind, mast, _esc(p.get("headline", "")), "".join(paras)))
    if p.get("stamp"):                                            # stamped on the paper (moves with it)
        doc = doc[:-6] + '<div class="stamp" id="stamp">%s</div></div>' % _esc(p["stamp"])
    body = ['<div class="abs desk"></div><div class="abs cam" id="cam">%s</div>' % doc]
    if p.get("source"):
        body.append('<div class="abs src mono" id="src">%s</div>' % _esc(p["source"]))
    body.append('<div class="vig"></div>')
    css = """
.desk{inset:0;background:radial-gradient(ellipse at 50% 35%,var(--bg1),var(--bg0) 75%)}
.cam{left:0;top:0;width:1920px;height:1080px;perspective:1600px}
#doc{position:absolute;left:50%;top:80px;width:1180px;margin-left:-590px;transform-origin:50% 40%;
  box-shadow:0 40px 90px rgba(0,0,0,.65),0 8px 20px rgba(0,0,0,.4)}
.paper{background:var(--paper);color:#1b1712;padding:56px 70px 70px;min-height:940px}
.paper:before{content:"";position:absolute;inset:0;opacity:.55;background-image:url(__NOISE__);background-size:256px 256px;pointer-events:none}
.paper:after{content:"";position:absolute;inset:0;pointer-events:none;background:linear-gradient(100deg,rgba(0,0,0,0) 48%,rgba(0,0,0,.07) 50%,rgba(0,0,0,0) 52%),
  linear-gradient(180deg,rgba(255,255,255,.18),rgba(0,0,0,.08))}
.mast{font-size:84px;font-weight:700;text-align:center;letter-spacing:.02em;border-bottom:4px double #2b241c;padding-bottom:10px}
.dl{display:flex;justify-content:space-between;font-size:24px;font-weight:700;border-bottom:2px solid #2b241c;padding:8px 2px;margin-bottom:24px}
.ofh{display:flex;gap:26px;align-items:center;border-bottom:3px solid #2b241c;padding-bottom:18px;margin-bottom:26px}
.seal{width:96px;height:96px;border-radius:50%;border:5px solid #8a1d1a;color:#8a1d1a;display:flex;align-items:center;justify-content:center;font-size:44px;font-weight:800}
.org{font-size:44px;font-weight:800;letter-spacing:.06em}.ref{font-size:24px;opacity:.75;margin-top:6px}
h1{font-size:62px;line-height:1.12;margin:6px 0 26px;font-weight:800}
.cols{column-count:2;column-gap:56px;font-size:31px;line-height:1.62;font-weight:500}
.cols p{margin:0 0 20px}
.hl{position:relative;padding:0 4px;border-radius:4px;background-image:linear-gradient(100deg,var(--mk) 0,var(--mk) 100%);
  background-repeat:no-repeat;background-size:0% 88%;background-position:0 70%;-webkit-box-decoration-break:clone;box-decoration-break:clone;font-weight:700}
.scan img{display:block;width:100%}
.scan .box{position:absolute;border-radius:6px;background:var(--mk);mix-blend-mode:multiply;transform-origin:0 50%}
.stamp{position:absolute;right:70px;bottom:90px;font-size:76px;font-weight:900;letter-spacing:.12em;color:#c8272d;border:8px solid #c8272d;
  padding:6px 26px;border-radius:12px;filter:url(#ink);mix-blend-mode:multiply;text-transform:uppercase;z-index:4}
.src{left:70px;bottom:250px;font-size:22px;color:var(--dim);letter-spacing:.06em}
#circ{position:absolute;pointer-events:none;overflow:visible}
"""
    js = """
let hb=null, R=null;
function setup(){document.documentElement.style.setProperty('--mk',D.col);
  hb=$('hlb'); const d=$('doc'); d.style.transform='none';
  if(hb){const r=hb.getBoundingClientRect();R={x:r.left+r.width/2,y:r.top+r.height/2,w:r.width,h:r.height,l:r.left,t:r.top};
    if(D.mode==='circle'){const ns='http://www.w3.org/2000/svg';const sv=document.createElementNS(ns,'svg');sv.id='circ';
      sv.setAttribute('width',r.width+80);sv.setAttribute('height',r.height+60);sv.style.left=(r.left-d.getBoundingClientRect().left-40)+'px';
      sv.style.top=(r.top-d.getBoundingClientRect().top-30)+'px';
      sv.innerHTML=`<ellipse id="el" cx="${r.width/2+40}" cy="${r.height/2+30}" rx="${r.width/2+30}" ry="${r.height/2+22}" fill="none" stroke="#d6322b" stroke-width="7" stroke-linecap="round" transform="rotate(-3 ${r.width/2+40} ${r.height/2+30})" style="filter:url(#rough)"/>`;
      d.appendChild(sv); const el=$('el'); const L=el.getTotalLength()*1.08; el.style.strokeDasharray=L; el.dataset.L=L;}}
}
function seek(t){
  const d=$('doc'); const a=P(t,0,1.2,'out'), push=P(t,S.hl-0.5,1.6,'inout');
  const rx=lerp(26,9,a)-4*push, rz=lerp(-5,-2.5,a), ty=lerp(140,0,a), sc=lerp(0.86,1,a)*(1+0.32*push);
  let ox=0, oy=0; if(R){ox=(960-R.x)*push*0.75; oy=(430-R.y)*push*0.75}
  d.style.transformOrigin=R?`${R.x-d.offsetLeft}px ${R.y-80}px`:'50% 40%';
  d.style.transform=`translate(${ox}px,${ty+oy}px) rotateX(${rx}deg) rotateZ(${rz+0.6*Math.sin(t*0.4)}deg) scale(${sc})`;
  d.style.opacity=clamp(t*5);
  const m=P(t,S.hl,0.75,'inout');
  if(hb){ if(D.mode==='circle'){const el=$('el'); if(el) el.style.strokeDashoffset=(+el.dataset.L)*(1-m)}
          else if(hb.classList.contains('box')){hb.style.transform=`scaleX(${m})`;hb.style.opacity=m>0?0.55:0}
          else hb.style.backgroundSize=`${(m*100).toFixed(2)}% 88%`;}
  const st=$('stamp'); if(st){const u=P(t,S.stamp,0.28,'slam');st.style.opacity=t>S.stamp?1:0;
    st.style.transform=`rotate(-11deg) scale(${lerp(2.4,1,u)})`}
  const sr=$('src'); if(sr) sr.style.opacity=P(t,0.6,0.6)
}
"""
    data = dict(col=col, mode=mode)
    cues = [(0.05, "flip"), (s["hl"], "swipe"), (s["hl"] + 0.5, "reveal")]
    if p.get("stamp"):
        cues.append((s["stamp"] + 0.26, "stamp"))
    return body, css, js, s, data, cues


def t_dossier_card(p, T, img):
    fields = [list(f) if isinstance(f, (list, tuple)) else [f.get("label", ""), f.get("value", "")]
              for f in (p.get("fields") or [])]
    t0 = 0.7
    per = min(0.85, max(0.35, (0.58 * T - t0) / max(1, len(fields))))
    s = dict(fields=[t0 + k * per for k in range(len(fields))], per=per, stamp=max(t0 + len(fields) * per, 0.66 * T),
             ts=0.5)
    u = img(p.get("photo") or p.get("key"), 0)
    ph = ('<img src="%s">' % u) if u else ('<svg viewBox="0 0 100 120" width="100%%" height="100%%"><rect width="100" height="120" '
                                           'fill="#2a2f36"/><circle cx="50" cy="44" r="22" fill="#59616c"/><path d="M12 120c4-30 22-42 38-42s34 12 38 42z" fill="#59616c"/></svg>')
    rows = "".join('<div class="row"><div class="lab">%s</div><div class="val" id="f%d"></div></div>' % (_esc(a), k)
                   for k, (a, _b) in enumerate(fields))
    body = ['<div class="abs bgd"></div><div class="abs card" id="card"><div class="tab">%s</div>' % _esc(p.get("id", "FILE No. 0001")),
            '<div class="phw"><div class="clip"></div><div class="ph">%s</div><div class="phc mono">%s</div></div>' % (ph, _esc(p.get("photo_caption", ""))),
            '<div class="info"><div class="kick mono">%s</div><div class="name">%s</div>%s<div class="ts mono" id="ts"></div></div>'
            % (_esc(p.get("kicker", "SUBJECT PROFILE")), _esc(p.get("title", "")), rows),
            '<div class="stamp" id="stamp">%s</div></div><div class="vig"></div>' % _esc(p.get("stamp", "CONFIDENTIAL"))]
    css = """
.bgd{inset:0;background:radial-gradient(ellipse at 40% 30%,var(--bg1),var(--bg0) 80%)}
.card{left:200px;top:90px;width:1520px;height:700px;background:linear-gradient(170deg,#e9dcc0,#d9c8a6);color:#1d1913;border-radius:8px 18px 18px 18px;
  box-shadow:0 50px 100px rgba(0,0,0,.6);display:flex;gap:56px;padding:60px 70px;transform-origin:50% 60%}
.card:before{content:"";position:absolute;inset:0;opacity:.6;background-image:url(__NOISE__);background-size:256px 256px;border-radius:inherit;pointer-events:none}
.tab{position:absolute;left:0;top:-54px;height:56px;padding:12px 30px;background:#d9c8a6;border-radius:14px 14px 0 0;font-weight:800;font-size:26px;letter-spacing:.12em}
.phw{position:relative;width:400px;flex:none;transform:rotate(-2.5deg)}
.ph{width:400px;height:500px;background:#ddd;padding:14px;box-shadow:0 14px 30px rgba(0,0,0,.35);background:#f6f2ea}
.ph img{width:100%;height:100%;object-fit:cover;filter:grayscale(.6) contrast(1.1)}
.phc{font-size:22px;margin-top:14px;text-align:center;opacity:.75}
.clip{position:absolute;left:170px;top:-30px;width:56px;height:110px;border:7px solid #8d939a;border-radius:28px;z-index:3;box-shadow:2px 4px 6px rgba(0,0,0,.3)}
.info{flex:1;position:relative}
.kick{font-size:24px;letter-spacing:.3em;color:#8a1d1a;font-weight:700}
.name{font-size:76px;font-weight:800;line-height:1.1;margin:8px 0 26px;border-bottom:3px solid rgba(0,0,0,.6);padding-bottom:16px}
.row{display:flex;gap:24px;align-items:baseline;margin:14px 0;font-size:36px}
.lab{width:260px;flex:none;font-weight:700;opacity:.6;font-size:28px;letter-spacing:.06em;text-transform:uppercase}
.val{font-weight:700;font-family:'JetBrains Mono','Doc Deva','Noto Sans Devanagari',monospace;min-height:44px}
.val .car{display:inline-block;width:14px;height:36px;background:#1d1913;margin-left:4px;vertical-align:-4px}
.ts{position:absolute;bottom:0;left:0;font-size:26px;opacity:.7;letter-spacing:.08em}
.stamp{position:absolute;right:80px;bottom:90px;font-size:84px;font-weight:900;color:#b3201b;border:9px solid #b3201b;padding:6px 30px;
  border-radius:14px;letter-spacing:.12em;filter:url(#ink);mix-blend-mode:multiply;text-transform:uppercase}
"""
    js = """
const G=D.fields.map(f=>graph(f[1]));
function seek(t){
  const c=$('card'); const a=P(t,0,0.9,'out');
  c.style.transform=`perspective(1800px) translateY(${(1-a)*160}px) rotateX(${(1-a)*16+2*Math.sin(t*0.4)}deg) rotateY(${-3+1.5*Math.sin(t*0.3)}deg) scale(${0.94+0.06*a})`;
  c.style.opacity=clamp(t*4);
  D.fields.forEach((f,k)=>{const n=Math.floor(clamp((t-S.fields[k])/(S.per*0.8))*G[k].length);const el=$('f'+k);
    const typing=t>=S.fields[k]&&n<G[k].length, blink=(Math.floor(t*3)%2===0);
    el.innerHTML=G[k].slice(0,n).join('').replace(/&/g,'&amp;').replace(/</g,'&lt;')+((typing||(k===D.fields.length-1&&t>S.fields[k]&&t<S.stamp&&blink))?'<span class="car"></span>':'')});
  const ts=$('ts'); const tsn=graph(D.ts); ts.textContent=tsn.slice(0,Math.floor(clamp((t-S.ts)/0.8)*tsn.length)).join('');
  const st=$('stamp'), u=P(t,S.stamp,0.26,'slam'); st.style.opacity=t>S.stamp?0.92:0;
  st.style.transform=`rotate(-12deg) scale(${lerp(2.6,1,u)})`;
  if(t>S.stamp&&t<S.stamp+0.3){const k=Math.sin((t-S.stamp)*80)*6*(1-(t-S.stamp)/0.3);c.style.transform+=` translate(${k}px,${k*0.5}px)`}
}
"""
    data = dict(fields=fields, ts=p.get("timestamp", ""))
    cues = [(x, "type") for x in s["fields"]] + [(s["stamp"] + 0.24, "stamp"), (s["stamp"] + 0.3, "reveal")]
    return body, css, js, s, data, cues


def t_timeline_3d(p, T, img):
    ev = p.get("events") or [{"date": "?", "title": ""}]
    n = len(ev)
    gap = 620
    t0 = 0.6
    per = (0.86 * T - t0) / max(1, n)
    s = dict(ev=[t0 + k * per for k in range(n)], per=per, gap=gap)
    nodes = "".join('<div class="node" id="n%d" style="left:%dpx"><div class="dot"></div><div class="pop" id="pp%d">'
                    '<div class="dt">%s</div><div class="tt">%s</div><div class="st">%s</div></div></div>'
                    % (k, 400 + k * gap, k, _esc(e.get("date", "")), _esc(e.get("title", "")), _esc(e.get("sub", "")))
                    for k, e in enumerate(ev))
    body = ['<div class="abs bgt"></div><canvas id="dust" class="abs" width="1920" height="1080"></canvas>',
            '<div class="abs world" id="world"><div class="floor"></div><div class="track" id="track"><div class="line"></div>'
            '<div class="glowl" id="glow"></div>%s</div></div>' % nodes]
    if p.get("title"):
        body.append('<div class="abs ttl" id="ttl">%s</div>' % _esc(p["title"]))
    body.append('<div class="vig"></div>')
    css = """
.bgt{inset:0;background:radial-gradient(ellipse at 50% 60%,var(--bg1),var(--bg0) 75%)}
.world{inset:0;perspective:1300px;perspective-origin:50% 30%}
.floor{position:absolute;left:-2000px;right:-2000px;top:640px;height:900px;transform:rotateX(72deg);transform-origin:50% 0;
  background-image:linear-gradient(rgba(255,255,255,.07) 2px,transparent 2px),linear-gradient(90deg,rgba(255,255,255,.07) 2px,transparent 2px);background-size:120px 120px;
  -webkit-mask-image:linear-gradient(#000,transparent 80%);mask-image:linear-gradient(#000,transparent 80%)}
.track{position:absolute;left:0;top:600px;height:10px;width:20000px}
.line{position:absolute;left:0;right:0;top:0;height:6px;background:rgba(255,255,255,.18);border-radius:3px}
.glowl{position:absolute;left:0;top:-1px;height:8px;background:var(--acc);box-shadow:0 0 24px var(--acc),0 0 60px var(--acc);border-radius:4px}
.node{position:absolute;top:3px}
.dot{position:absolute;width:34px;height:34px;left:-17px;top:-17px;border-radius:50%;background:var(--bg0);border:5px solid rgba(255,255,255,.35)}
.pop{position:absolute;left:-250px;bottom:46px;width:500px;text-align:center;transform-origin:50% 100%}
.dt{font-size:96px;font-weight:800;color:var(--acc2);line-height:1;text-shadow:0 0 30px rgba(0,0,0,.6)}
.tt{font-size:44px;font-weight:800;margin-top:12px;line-height:1.15}
.st{font-size:28px;color:var(--dim);margin-top:8px;font-weight:600}
.ttl{left:80px;top:64px;font-size:34px;font-weight:800;letter-spacing:.2em;text-transform:uppercase;color:var(--dim);border-left:6px solid var(--acc);padding-left:18px}
"""
    js = """
function seek(t){
  dust($('dust'),t,40,7,'255,236,200',0.20);
  const n=S.ev.length; let x=0, act=-1;
  for(let k=0;k<n;k++){ const u=P(t,S.ev[k]-0.45,0.9,'inout'); x=lerp(x,k*S.gap,u); if(t>=S.ev[k]) act=k }
  const tr=$('track'); tr.style.transform=`translateX(${960-400-x-60*Math.sin(t*0.25)}px)`;
  $('glow').style.width=(400+x+P(t,S.ev[Math.max(0,act)],S.per,'soft')*80)+'px';
  for(let k=0;k<n;k++){const u=P(t,S.ev[k],0.6,'back'),pp=$('pp'+k),dot=$('n'+k).firstChild;const on=t>=S.ev[k];
    const old=act>k?0.38:1;
    pp.style.opacity=clamp((t-S.ev[k])*5)*old; pp.style.transform=`translateY(${(1-u)*50}px) scale(${0.8+0.2*u})`; mblur(pp,V(t,S.ev[k],0.6,'back')*1.2);
    dot.style.borderColor=on?'var(--acc)':'rgba(255,255,255,.35)'; dot.style.boxShadow=on?`0 0 ${30+10*Math.sin(t*4+k)}px var(--acc)`:'none';
    dot.style.background=on?'#fff':'var(--bg0)'}
  if($('ttl')) $('ttl').style.opacity=P(t,0.1,0.6);
}
"""
    cues = [(x, "node") for x in s["ev"]] + [(0.05, "slide")]
    return body, css, js, s, dict(), cues


def _fmt_num(v, dec, sep=True):
    s = ("{:,.%df}" % dec).format(v) if sep else ("{:.%df}" % dec).format(v)
    return s


def t_stat_kinetic(p, T, img):
    v1 = float(p.get("value", 100))
    v0 = float(p.get("from", 0))
    dec = int(p.get("decimals", 0 if abs(v1) >= 100 else 1 if v1 != int(v1) else 0))
    s = dict(count0=0.35, count1=max(1.2, 0.55 * T), bars=0.45 * T, label=0.25)
    final = _fmt_num(v1, dec)
    nd = sum(c.isdigit() for c in final)
    bars = p.get("bars") or []
    meter = p.get("meter")
    line = p.get("line")
    body = ['<div class="abs bgs"></div><canvas id="dust" class="abs" width="1920" height="1080"></canvas>',
            '<div class="abs wrap" id="wrap"><div class="kick" id="kick">%s</div>' % _esc(p.get("kicker", "")),
            '<div class="num" id="num"><span class="pre">%s</span><span id="odo"></span><span class="suf">%s</span></div>'
            % (_esc(p.get("prefix", "")), _esc(p.get("suffix", ""))),
            '<div class="lab" id="lab">%s</div>' % _esc(p.get("label", ""))]
    if bars:
        mx = max(float(b.get("value", 0)) for b in bars) or 1
        body.append('<div class="bars">%s</div>' % "".join(
            '<div class="bar"><div class="bl">%s</div><div class="bt"><div class="bf %s" id="b%d" data-w="%.4f"></div></div>'
            '<div class="bv" id="bv%d"></div></div>' % (_esc(b.get("label", "")), "hi" if b.get("hi") else "", k,
                                                        float(b.get("value", 0)) / mx, k) for k, b in enumerate(bars)))
    if meter:
        body.append('<div class="meters">%s</div>' % "".join(
            '<div class="mt"><div class="ml">%s</div><div class="mtt"><div class="mtf %s" id="m%d"></div></div><div class="mv" id="mv%d"></div></div>'
            % (_esc(m.get("label", "")), "hi" if k == 0 else "", k, k) for k, m in enumerate(
                [meter] + ([meter["compare"]] if meter.get("compare") else []))))
    if line:
        body.append('<svg class="ln" width="1200" height="300" viewBox="0 0 1200 300"><path id="lp" fill="none" stroke="var(--acc)" '
                    'stroke-width="7" stroke-linecap="round" stroke-linejoin="round" style="filter:drop-shadow(0 0 12px var(--acc))"/></svg>')
    body.append('</div><div class="vig"></div>')
    css = """
.bgs{inset:0;background:radial-gradient(ellipse at 50% 40%,var(--bg1),var(--bg0) 75%)}
.wrap{left:0;right:0;top:80px;text-align:center}
.kick{font-size:34px;letter-spacing:.3em;font-weight:800;color:var(--acc2);text-transform:uppercase}
.num{font-size:230px;font-weight:800;line-height:1.05;margin-top:6px;display:inline-flex;align-items:flex-end;letter-spacing:-.01em;
  text-shadow:0 10px 50px rgba(0,0,0,.5)}
.pre,.suf{font-size:120px;color:var(--acc);margin:0 10px 30px}
#odo{display:inline-flex;overflow:hidden;height:242px}
.dg{display:inline-block;height:242px;overflow:hidden;position:relative;width:.62em}
.dg .strip{position:absolute;left:0;top:0;display:flex;flex-direction:column}
.dg .strip span{height:242px;line-height:242px;display:block;text-align:center}
.sp{display:inline-block;width:.32em;height:242px;line-height:242px}
.lab{font-size:48px;font-weight:700;color:var(--text);margin-top:4px}
.bars{width:1260px;margin:44px auto 0;text-align:left}
.bar{display:flex;align-items:center;gap:26px;margin:16px 0}
.bl{width:300px;font-size:34px;font-weight:700;text-align:right}
.bt{flex:1;height:46px;background:rgba(255,255,255,.08);border-radius:10px;overflow:hidden}
.bf{height:100%;width:0;background:linear-gradient(90deg,var(--dim),#fff);border-radius:10px}
.bf.hi{background:linear-gradient(90deg,var(--acc),var(--acc2));box-shadow:0 0 30px var(--acc)}
.bv{width:220px;font-size:36px;font-weight:800}
.meters{width:1200px;margin:50px auto 0}
.mt{display:flex;align-items:center;gap:26px;margin:22px 0}.ml{width:300px;text-align:right;font-size:36px;font-weight:700}
.mtt{flex:1;height:60px;border-radius:30px;background:rgba(255,255,255,.08);overflow:hidden}.mtf{height:100%;width:0;border-radius:30px;background:var(--dim)}
.mtf.hi{background:linear-gradient(90deg,var(--acc),var(--acc2))}.mv{width:200px;font-size:40px;font-weight:800;text-align:left}
.ln{display:block;margin:40px auto 0}
"""
    js = """
let cols=[];
function setup(){const o=$('odo'); const f=D.final; let h=''; let k=0;
  for(const ch of f){ if(/[0-9]/.test(ch)){ let sp=''; for(let r=0;r<2;r++) for(let d=0;d<10;d++) sp+=`<span>${digits(d)}</span>`;
      h+=`<span class="dg"><span class="strip" id="dg${k}">${sp}</span></span>`; k++ } else h+=`<span class="sp">${ch==='.'?'.':(D.deva&&ch===','?',':ch)}</span>` }
  o.innerHTML=h; cols=k;
  if(D.line){const v=D.line,mx=Math.max(...v),mn=Math.min(...v);const pts=v.map((y,i)=>[i*1200/(v.length-1),280-(y-mn)/(mx-mn||1)*260]);
    const lp=$('lp');lp.setAttribute('d','M'+pts.map(q=>q.join(',')).join(' L'));const L=lp.getTotalLength();lp.style.strokeDasharray=L;lp.dataset.L=L}}
function seek(t){
  dust($('dust'),t,30,3,'255,255,255',0.12);
  const u=P(t,S.count0,S.count1-S.count0,'inout'); const v=lerp(D.v0,D.v1,u);
  // odometer: digit k (from the right) shows floor(v/10^k) mod 10, with a continuous roll
  const scale=Math.pow(10,D.dec), iv=Math.abs(v)*scale;
  for(let k=0;k<cols;k++){const col=cols-1-k; const q=iv/Math.pow(10,k); const base=Math.floor(q)%10;
    const roll=k===0?(q-Math.floor(q)):Math.max(0,(iv/Math.pow(10,k-1))%10-9);   // carries roll like an odometer
    const el=$('dg'+col); if(!el) continue; el.style.transform=`translateY(${-(base+roll)*242}px)`;
    el.parentNode.style.opacity=(k>0&&iv<Math.pow(10,k)-0.5)?0.16:1;
    mblur(el.parentNode,k<2?V(t,S.count0,S.count1-S.count0,'inout')*0.6:0,1,6) }
  const w=$('wrap'); const a=P(t,0,0.7,'out'); w.style.transform=`translateY(${(1-a)*60}px) scale(${0.95+0.05*a+0.015*P(t,S.count1,0.4,'back')})`; w.style.opacity=clamp(t*4);
  $('kick').style.opacity=P(t,S.label,0.5); $('lab').style.opacity=P(t,S.count1-0.2,0.6);
  (D.bars||[]).forEach((b,k)=>{const e=$('b'+k);const q=P(t,S.bars+k*0.22,0.9,'out');e.style.width=(q*e.dataset.w*100)+'%';
    const bd=b.decimals!=null?b.decimals:(Number.isInteger(+b.value)?0:1);
    $('bv'+k).textContent=digits(((+b.value)*q).toLocaleString('en-US',{minimumFractionDigits:bd,maximumFractionDigits:bd}))+(b.unit||'')});
  if(D.meter){const ms=[D.meter].concat(D.meter.compare?[D.meter.compare]:[]);ms.forEach((m,k)=>{const q=P(t,S.bars+k*0.3,1.0,'out');
    $('m'+k).style.width=(q*Math.min(1,m.value/(D.meter.max||100))*100)+'%';$('mv'+k).textContent=digits(Math.round(m.value*q))+(D.meter.unit||'')})}
  if(D.line){const lp=$('lp');lp.style.strokeDashoffset=(+lp.dataset.L)*(1-P(t,S.bars,1.4,'inout'))}
}
"""
    data = dict(final=final, v0=v0, v1=v1, dec=dec, bars=bars, meter=meter, line=line, nd=nd)
    cues = [(s["count0"] + k * 0.16, "count") for k in range(int((s["count1"] - s["count0"]) / 0.16))] + \
           [(s["count1"], "hit")] + [(s["bars"] + k * 0.22, "node") for k in range(len(bars))]
    return body, css, js, s, data, cues


def t_split_compare(p, T, img):
    L, R = p.get("left") or {}, p.get("right") or {}
    mode = p.get("mode", "compare")
    s = dict(div=0.35, vs=0.95, lines=1.25, step=min(0.5, max(0.25, (0.6 * T - 1.25) / max(1, len(_lines(L.get("lines"))) +
                                                                                       len(_lines(R.get("lines")))))))

    def side(d, k, icon):
        u = img(d.get("key") or d.get("img"), k)
        bg = ('<img class="sbg" src="%s">' % u) if u else ""
        ls = "".join('<li id="l%s%d"><b class="ic %s">%s</b>%s</li>' % ("LR"[k], j, icon, {"ok": "✓", "no": "✕"}.get(icon, "•"),
                                                                     _esc(x)) for j, x in enumerate(_lines(d.get("lines"))))
        return ('<div class="side s%d" id="s%d">%s<div class="shade"></div><div class="cnt"><div class="tag">%s</div>'
                '<div class="h">%s</div><ul>%s</ul></div></div>' % (k, k, bg, _esc(d.get("tag", "")), _esc(d.get("title", "")), ls))
    il, ir = ("no", "ok") if mode == "myth_reality" else ("", "")
    body = ['<div class="abs bgx"></div>', side(L, 0, il), side(R, 1, ir),
            '<div class="abs divd" id="divd"></div><div class="abs vs" id="vs">%s</div><div class="vig"></div>' % _esc(p.get("vs", "VS"))]
    css = """
.bgx{inset:0;background:var(--bg0)}
.side{position:absolute;top:0;bottom:0;width:960px;overflow:hidden}
.s0{left:0;background:linear-gradient(160deg,var(--bg1),var(--bg0))}.s1{left:960px;background:linear-gradient(200deg,var(--panel),var(--bg0))}
.sbg{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
.s0 .sbg{filter:grayscale(.55) brightness(.6) contrast(1.05)}.s1 .sbg{filter:saturate(1.05) brightness(.62)}
.shade{position:absolute;inset:0;background:linear-gradient(0deg,rgba(0,0,0,.75),rgba(0,0,0,.15) 60%)}
.cnt{position:absolute;left:90px;right:70px;top:120px}
.tag{display:inline-block;padding:8px 22px;border-radius:999px;font-size:28px;font-weight:800;letter-spacing:.16em;text-transform:uppercase;background:rgba(255,255,255,.14);border:1.5px solid rgba(255,255,255,.3)}
.s1 .tag{background:var(--acc);border-color:var(--acc)}
.h{font-size:78px;font-weight:800;line-height:1.1;margin:22px 0 30px;text-shadow:0 6px 30px rgba(0,0,0,.6)}
ul{list-style:none;padding:0;margin:0}li{font-size:38px;font-weight:600;margin:16px 0;display:flex;gap:18px;align-items:baseline;line-height:1.3}
.ic{flex:none;width:48px;height:48px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;font-size:28px;background:rgba(255,255,255,.18)}
.ic.no{background:#c8272d}.ic.ok{background:#2fae6a}
.divd{top:0;bottom:0;width:8px;margin-left:-4px;background:#fff;box-shadow:0 0 30px var(--acc),0 0 80px var(--acc)}
.vs{width:150px;height:150px;margin:-75px 0 0 -75px;top:420px;border-radius:50%;background:var(--acc);display:flex;align-items:center;justify-content:center;
  font-size:56px;font-weight:900;box-shadow:0 0 0 10px rgba(255,255,255,.15),0 20px 60px rgba(0,0,0,.6)}
"""
    js = """
function seek(t){
  const u=P(t,S.div,0.9,'inout'); const x=lerp(0,960,u)+14*Math.sin(t*0.6)*P(t,S.vs,1);
  $('divd').style.left=x+'px'; $('vs').style.left=x+'px';
  $('s0').style.width=x+'px'; $('s1').style.left=x+'px'; $('s1').style.width=(1920-x)+'px';
  $('s0').style.clipPath=`inset(0 0 0 0)`;
  const b=P(t,S.vs,0.45,'back'); $('vs').style.transform=`scale(${b}) rotate(${(1-b)*-90}deg)`; $('vs').style.opacity=b>0?1:0;
  let j=0; for(const side of ['L','R']){ let k=0; while($('l'+side+k)){ const e=$('l'+side+k); const q=P(t,S.lines+j*S.step,0.5,'out');
      e.style.opacity=q; e.style.transform=`translateX(${(1-q)*(side==='L'?-60:60)}px)`; k++; j++ } }
  document.querySelectorAll('.sbg').forEach((im,k)=>{im.style.transform=`scale(${1.08+0.04*t/T}) translateX(${(k?-1:1)*10*t/T}px)`});
}
"""
    nl = len(_lines(L.get("lines"))) + len(_lines(R.get("lines")))
    cues = [(s["div"], "slide"), (s["vs"], "hit")] + [(s["lines"] + j * s["step"], "tick") for j in range(nl)]
    return body, css, js, s, dict(), cues


def t_quote_cinema(p, T, img):
    words = (p.get("quote") or "").split()
    s = dict(w0=0.5, wstep=min(0.32, max(0.08, (0.6 * T - 0.5) / max(1, len(words)))), bar=0.2)
    s["author"] = s["w0"] + len(words) * s["wstep"] + 0.3
    ws = " ".join('<span class="w" id="w%d">%s</span>' % (k, _esc(w)) for k, w in enumerate(words))
    u = img(p.get("key"), 0)
    body = ['<div class="abs bgq"></div>', ('<img class="abs qimg" id="qimg" src="%s">' % u) if u else "",
            '<canvas id="dust" class="abs" width="1920" height="1080"></canvas><div class="abs light" id="light"></div>',
            '<div class="abs qw"><div class="mk serif" id="mk">&ldquo;</div><div class="bar" id="bar"></div><div class="q" id="q">%s</div>'
            '<div class="au" id="au"><b>%s</b> %s</div></div><div class="vig"></div>'
            % (ws, _esc(p.get("author", "")), _esc(" · ".join(x for x in (p.get("role"), str(p.get("year") or "")) if x)))]
    css = """
.bgq{inset:0;background:radial-gradient(ellipse at 30% 40%,var(--bg1),var(--bg0) 70%)}
.qimg{inset:0;width:100%;height:100%;object-fit:cover;opacity:.22;filter:grayscale(.7) blur(2px)}
.light{inset:0;background:radial-gradient(ellipse 50% 70% at 20% 20%,rgba(255,190,120,.18),rgba(0,0,0,0) 70%);mix-blend-mode:screen}
.qw{left:220px;right:220px;top:150px}
.mk{font-size:300px;line-height:.6;color:var(--acc);opacity:.85;height:150px}
.bar{width:0;height:8px;background:var(--acc);box-shadow:0 0 20px var(--acc);margin:10px 0 40px}
.q{font-size:76px;line-height:1.32;font-weight:700}
.w{display:inline-block;margin-right:.18em}
.au{margin-top:44px;font-size:38px;color:var(--dim);font-weight:600}.au b{color:var(--text)}
"""
    js = """
function seek(t){
  dust($('dust'),t,70,11,'255,226,190',0.26);
  const L=$('light'); L.style.transform=`translate(${60*Math.sin(t*0.2)}px,${20*Math.cos(t*0.17)}px)`;
  $('mk').style.opacity=0.85*P(t,0.05,0.6); $('mk').style.transform=`translateY(${(1-P(t,0.05,0.8))*30}px)`;
  $('bar').style.width=(P(t,S.bar,1.0,'inout')*260)+'px';
  for(let k=0;$('w'+k);k++){const e=$('w'+k);const q=P(t,S.w0+k*S.wstep,0.7,'out');e.style.opacity=q;
    e.style.transform=`translateY(${(1-q)*24}px)`; e.style.filter=q<1?`blur(${(1-q)*10}px)`:'none'}
  $('au').style.opacity=P(t,S.author,0.7); const qi=$('qimg'); if(qi) qi.style.transform=`scale(${1.05+0.05*t/T})`;
}
"""
    cues = [(0.05, "reveal"), (s["author"], "node")]
    return body, css, js, s, dict(), cues


def t_chapter_title(p, T, img):
    num = p.get("number", "")
    num = str(num).translate(DEVA_DIGITS) if p.get("deva_digits", True) and str(num).isdigit() else str(num)
    if num.isdigit() or (num and all("०" <= c <= "९" for c in num)):
        num = num.zfill(2) if num.isdigit() else ("०" + num if len(num) == 1 else num)
    s = dict(hit=0.45, sweep=1.0, sub=1.25)
    u = img(p.get("key"), 0)
    body = ['<div class="abs bgc"></div>', ('<img class="abs cimg" id="cimg" src="%s">' % u) if u else "",
            '<div class="abs bignum" id="bn">%s</div>' % _esc(num),
            '<div class="abs cw"><div class="kick" id="ck">%s</div><div class="tw"><div class="ti" id="ti">%s</div>'
            '<div class="sw" id="sw">%s</div></div><div class="rule" id="ru"></div><div class="sub" id="cs">%s</div></div>'
            '<div class="vig"></div><div class="abs flash" id="fl"></div>'
            % (_esc(p.get("kicker", "CHAPTER")), _esc(p.get("title", "")), _esc(p.get("title", "")), _esc(p.get("sub", "")))]
    css = """
.bgc{inset:0;background:radial-gradient(ellipse at 50% 50%,var(--bg1),var(--bg0) 70%)}
.cimg{inset:0;width:100%;height:100%;object-fit:cover;opacity:.28;filter:grayscale(.5) brightness(.8)}
.bignum{right:60px;top:-60px;font-size:720px;font-weight:900;line-height:1;color:transparent;-webkit-text-stroke:3px rgba(255,255,255,.10)}
.cw{left:150px;right:150px;top:300px}
.kick{font-size:38px;font-weight:800;letter-spacing:.42em;color:var(--acc);text-transform:uppercase}
.tw{position:relative;margin-top:16px}
.ti{font-size:140px;font-weight:900;line-height:1.08;text-shadow:0 14px 60px rgba(0,0,0,.6)}
.sw{position:absolute;inset:0;font-size:140px;font-weight:900;line-height:1.08;color:transparent;
  background:linear-gradient(100deg,rgba(255,255,255,0) 40%,rgba(255,255,255,.95) 50%,rgba(255,255,255,0) 60%);background-size:300% 100%;
  -webkit-background-clip:text;background-clip:text}
.rule{height:6px;background:var(--acc);width:0;margin:34px 0 26px;box-shadow:0 0 24px var(--acc)}
.sub{font-size:46px;font-weight:600;color:var(--dim)}
.flash{inset:0;background:#fff;opacity:0;mix-blend-mode:screen}
"""
    js = """
function seek(t){
  const m=P(t,S.hit-0.25,0.6,'snap'); const ti=$('ti');
  ti.style.clipPath=`inset(${(1-m)*100}% 0 0 0)`; ti.style.transform=`translateY(${(1-m)*80}px)`; mblur(ti,V(t,S.hit-0.25,0.6,'snap')*1.2);
  $('sw').style.clipPath=ti.style.clipPath; $('sw').style.transform=ti.style.transform;
  $('sw').style.backgroundPosition=`${lerp(130,-30,P(t,S.sweep,1.1,'inout'))}% 0`;
  $('ck').style.opacity=P(t,0.05,0.5); $('ck').style.letterSpacing=lerp(0.8,0.42,P(t,0.05,1.2))+'em';
  $('ru').style.width=(P(t,S.hit,0.9,'out')*520)+'px'; $('cs').style.opacity=P(t,S.sub,0.6);
  $('bn').style.transform=`translateX(${-40*t/T}px) scale(${1+0.04*t/T})`; $('bn').style.opacity=P(t,0,0.8)*1;
  $('fl').style.opacity=t>=S.hit?Math.max(0,0.35*(1-(t-S.hit)/0.18)):0;
  const ci=$('cimg'); if(ci) ci.style.transform=`scale(${1.04+0.06*t/T})`;
}
"""
    cues = [(max(0.0, s["hit"] - 0.35), "riser"), (s["hit"], "chapter"), (s["sweep"], "whoosh")]
    return body, css, js, s, dict(), cues


def t_checklist_pro(p, T, img):
    items = [x if isinstance(x, dict) else {"text": x} for x in (p.get("items") or [])]
    n = len(items)
    t0 = 0.8
    per = min(0.9, max(0.35, (0.72 * T - t0) / max(1, n)))
    s = dict(items=[t0 + k * per for k in range(n)], per=per)
    rows = "".join('<div class="it" id="r%d"><div class="bx" id="bx%d"><span class="mk" id="mk%d">%s</span></div>'
                   '<div class="tx" id="tx%d">%s</div></div>' % (k, k, k, "✕" if it.get("state") == "cross" else "✓", k,
                                                                _esc(it.get("text", ""))) for k, it in enumerate(items))
    body = ['<div class="abs bgk"></div><div class="abs ck" id="ck"><div class="hd"><div class="t">%s</div><div class="pc mono" id="pc">0/%d</div></div>'
            '<div class="pb"><div class="pf" id="pf"></div></div>%s</div><div class="vig"></div>' % (_esc(p.get("title", "")), n, rows)]
    css = """
.bgk{inset:0;background:radial-gradient(ellipse at 50% 35%,var(--bg1),var(--bg0) 75%)}
.ck{left:380px;right:380px;top:70px;background:linear-gradient(160deg,rgba(255,255,255,.10),rgba(255,255,255,.04));border:1.5px solid rgba(255,255,255,.18);
  border-radius:34px;padding:44px 60px 40px;box-shadow:0 40px 100px rgba(0,0,0,.55);backdrop-filter:blur(8px)}
.hd{display:flex;justify-content:space-between;align-items:center}.t{font-size:56px;font-weight:800}.pc{font-size:34px;color:var(--acc2);font-weight:700}
.pb{height:12px;border-radius:6px;background:rgba(255,255,255,.1);margin:22px 0 26px;overflow:hidden}.pf{height:100%;width:0;background:linear-gradient(90deg,var(--acc),var(--acc2))}
.it{display:flex;align-items:center;gap:30px;margin:20px 0}
.bx{width:68px;height:68px;flex:none;border-radius:16px;border:4px solid rgba(255,255,255,.4);position:relative}
.mk{position:absolute;left:50%;top:50%;font-size:64px;font-weight:900;line-height:1;transform:translate(-50%,-56%);color:#2fd07a;text-shadow:0 0 20px rgba(47,208,122,.6)}
.tx{font-size:42px;font-weight:600;position:relative;line-height:1.25}
.tx.done:after{content:"";position:absolute;left:0;top:55%;height:4px;width:var(--sw,0);background:rgba(255,255,255,.55)}
"""
    js = """
function seek(t){
  const c=$('ck'),a=P(t,0,0.8,'out'); c.style.transform=`perspective(1600px) rotateX(${(1-a)*14}deg) translateY(${(1-a)*70}px)`; c.style.opacity=clamp(t*4);
  let done=0;
  D.items.forEach((it,k)=>{const r=$('r'+k); const q=P(t,0.25+k*0.1,0.55,'out'); r.style.opacity=q; r.style.transform=`translateX(${(1-q)*-40}px)`;
    const u=P(t,S.items[k],0.32,'back'), on=t>=S.items[k]; const mk=$('mk'+k);
    mk.style.opacity=on?1:0; mk.style.transform=`translate(-50%,-56%) scale(${lerp(2.2,1,u)}) rotate(${(1-u)*-25}deg)`;
    if(it.state==='cross'){mk.style.color='#ff5a52';mk.style.textShadow='0 0 20px rgba(255,90,82,.6)'}
    $('bx'+k).style.borderColor=on?(it.state==='cross'?'#ff5a52':'#2fd07a'):'rgba(255,255,255,.4)';
    const tx=$('tx'+k); if(it.strike){tx.classList.add('done');tx.style.setProperty('--sw',(P(t,S.items[k]+0.15,0.4)*100)+'%')}
    tx.style.opacity=on&&it.dim?0.55:1; if(on) done++});
  $('pc').textContent=digits(done+'/'+D.items.length); $('pf').style.width=(D.items.length?done/D.items.length*100:0)+'%';
}
"""
    cues = [(x, "check") for x in s["items"]]
    return body, css, js, s, dict(items=items), cues


TEMPLATES = dict(evidence_board=t_evidence_board, document_highlight=t_document_highlight, dossier_card=t_dossier_card,
                 timeline_3d=t_timeline_3d, stat_kinetic=t_stat_kinetic, split_compare=t_split_compare,
                 quote_cinema=t_quote_cinema, chapter_title=t_chapter_title, checklist_pro=t_checklist_pro)


# ====================================================================== build / render
def image_refs(p):
    """Media keys / paths a scene's p uses (for resolving + cache keys)."""
    out = []
    for k in ("key", "img", "photo"):
        if p.get(k):
            out.append(p[k])
    for it in p.get("items") or []:
        if isinstance(it, dict) and (it.get("key") or it.get("img")):
            out.append(it.get("key") or it.get("img"))
    for side in ("left", "right"):
        d = p.get(side) or {}
        if d.get("key") or d.get("img"):
            out.append(d.get("key") or d.get("img"))
    return out


def make_resolver(media):
    """ref (manifest key or a file path) + index -> file:// URL (photos only) or ''."""
    def img(ref, n=0):
        if not ref:
            return ""
        if os.path.isfile(str(ref)):
            return "file://" + os.path.abspath(ref)
        files = [f for f in (media or {}).get(ref, []) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        return ("file://" + os.path.abspath(files[n % len(files)])) if files else ""
    return img


def build_html(scene, theme, media, out_html, deva=None):
    ty = scene["type"]
    p = scene.get("p", {})
    T = float(scene["dur"])
    body, css, js, sched, data, cues = TEMPLATES[ty](p, T, make_resolver(media))
    d = dict(p=p, s=sched, T=T, deva=bool(p.get("deva_digits", deva if deva is not None else False)))
    d.update(data)
    html = (BASE.replace("__GF__", PL.google_fonts_css()).replace("__FACES__", PL.font_faces_css()).replace("__FONT__", PL.FONT_STACK)
            .replace("__VARS__", _vars(theme)).replace("__BODYBG__", theme["bg0"]).replace("__CSS__", css)
            .replace("__BODY__", "".join(body)).replace("__JS__", js).replace("__DATA__", json.dumps(d, ensure_ascii=False))
            .replace("__NOISE__", noise_uri()))
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    open(out_html, "w", encoding="utf-8").write(html)
    return cues


def cues(scene, media=None):
    """Semantic SFX cues (local seconds) -- same schedule the page animates with."""
    try:
        r = TEMPLATES[scene["type"]](scene.get("p", {}), float(scene["dur"]), make_resolver(media))
    except Exception:                                              # noqa: BLE001
        return []
    return [(t, k) for t, k in r[5] if 0 <= t < scene["dur"]]


def spec(scene, theme, media):
    files = [PL.file_sig(make_resolver(media)(r, 0).replace("file://", "")) for r in image_refs(scene.get("p", {}))]
    return dict(v=VERSION, type=scene["type"], p=scene.get("p", {}), dur=round(scene["dur"], 3), theme=theme, files=files)


def render_plate(scene, theme, media, out_mp4, key, ow, oh, cache_dir, times=None, log=print, deva=None):
    """HTML page -> plate (every frame unless `times`).  Returns ("html", path) or raises."""
    n = max(1, int(round(scene["dur"] * PL.FPS)))
    times = [k / PL.FPS for k in range(n)] if times is None else times
    html = os.path.join(cache_dir, "html", "%s_%s.html" % (scene["type"], key))
    build_html(scene, theme, media, html, deva)
    t0 = time.time()
    pg = PL.Page(scale=ow / 1920.0)
    wr = None
    try:
        pg.open(html, ready_timeout=40)
        wr = PL.PlateWriter(out_mp4, ow, oh, key)
        for t in times:
            pg.seek(t, 4000)
            wr.write(pg.shot(jpeg=ow > 1920))
        wr.close()
    except Exception:
        if wr is not None:
            wr.abort()
        raise
    finally:
        pg.close()
    errs = [x for x in pg.log if x.startswith("pageerror")]
    log("    gfx %-18s %d frames, %.0fs%s" % (scene["type"], len(times), time.time() - t0,
                                             ("  JS: " + errs[0][:120]) if errs else ""))
    return "html", out_mp4


# ====================================================================== fallback (no browser)
def fallback_scene(scene):
    """v1 doc_kit card that carries the same content (used when Chromium is unavailable)."""
    ty, p = scene["type"], scene.get("p", {})
    first = lambda *ks: next((p[k] for k in ks if p.get(k)), "")          # noqa: E731
    if ty == "chapter_title":
        return dict(scene, type="title", p=dict(kicker=p.get("kicker", ""), title=p.get("title", ""), sub=p.get("sub", ""),
                                                num=str(p.get("number", ""))))
    if ty == "document_highlight":
        return dict(scene, type="news_highlight", p=dict(kicker=p.get("masthead", ""), title=p.get("headline", ""),
                                                         lines=_lines(p.get("body"))[:4], hl=p.get("highlight", "")))
    if ty in ("checklist_pro", "timeline_3d"):
        rows = [x.get("text") if isinstance(x, dict) else x for x in (p.get("items") or [])] or \
               ["%s — %s" % (e.get("date", ""), e.get("title", "")) for e in (p.get("events") or [])]
        return dict(scene, type="numbered", p=dict(title=first("title"), items=rows[:6]))
    if ty == "stat_kinetic":
        return dict(scene, type="statement", p=dict(lines=["%s%s%s" % (p.get("prefix", ""), _fmt_num(float(p.get("value", 0)),
                    int(p.get("decimals", 0))), p.get("suffix", "")), p.get("label", "")], size=110))
    if ty == "split_compare":
        L, R = p.get("left") or {}, p.get("right") or {}
        return dict(scene, type="statement", p=dict(lines=[L.get("title", ""), "vs  " + R.get("title", "")], size=90))
    if ty == "quote_cinema":
        return dict(scene, type="statement", p=dict(lines=[p.get("quote", "")], size=72, chip=p.get("author", "")))
    if ty == "dossier_card":
        return dict(scene, type="statement", p=dict(lines=[p.get("title", "")] + ["%s: %s" % tuple(f) for f in
                                                                                  (p.get("fields") or [])[:2]], size=72,
                                                    stamp=p.get("stamp", "CONFIDENTIAL")))
    items = p.get("items") or []
    return dict(scene, type="statement", p=dict(lines=[first("title")] + [i.get("label", "") for i in items[:2] if isinstance(i, dict)],
                                                size=80))


# ====================================================================== A-roll glass callouts
CALLOUT_CSS = """
.co{position:absolute;left:40px;top:40px;width:620px;padding:34px 38px 34px 44px;border-radius:30px;color:#fff;
  background:linear-gradient(140deg,rgba(255,255,255,.20),rgba(255,255,255,.06));border:1.5px solid rgba(255,255,255,.34);
  box-shadow:0 30px 70px rgba(0,0,0,.35),inset 0 1px 0 rgba(255,255,255,.45);transform-origin:50% 50%}
.co .bar{position:absolute;left:0;top:28px;bottom:28px;width:7px;border-radius:0 7px 7px 0;background:var(--acc);box-shadow:0 0 20px var(--acc)}
.co .k{font-size:24px;font-weight:800;letter-spacing:.26em;text-transform:uppercase;color:var(--acc2)}
.co .v{font-size:96px;font-weight:900;line-height:1.02;margin-top:6px;text-shadow:0 6px 30px rgba(0,0,0,.35)}
.co .t{font-size:50px;font-weight:800;line-height:1.16;margin-top:6px;text-shadow:0 4px 20px rgba(0,0,0,.35)}
.co .s{font-size:31px;font-weight:600;opacity:.9;margin-top:12px;line-height:1.3}
.co .ic{position:absolute;right:30px;top:28px;width:74px;height:74px;border-radius:22px;background:var(--acc);display:flex;align-items:center;
  justify-content:center;font-size:40px;font-weight:900;box-shadow:0 10px 30px rgba(0,0,0,.35)}
"""
CALLOUT_JS = """
function seek(t){const c=$('co');const a=P(t,0,0.55,'out'),x=P(t,D.hold,0.35,'in');const dir=D.side==='left'?-1:1;
  const ry=dir*-16*(1-0.25*a)+1.5*Math.sin(t*0.9);
  c.style.opacity=a*(1-x); c.style.transform=`perspective(1400px) translate(${dir*(1-a)*90+dir*x*60}px,${4*Math.sin(t*1.4)}px) rotateY(${ry}deg) rotateX(${2*Math.sin(t*0.7)}deg) scale(${0.9+0.1*a})`;
  c.style.filter=a<1||x>0?`blur(${(1-a)*12+x*8}px)`:'none';
  const v=$('cv'); if(v&&D.count){const u=P(t,0.25,0.9,'inout');v.textContent=digits(Math.round(D.count*u).toLocaleString('en-US'))+(D.unit||'')}
  for(let k=0;$('cl'+k);k++){const e=$('cl'+k);const q=P(t,0.3+0.12*k,0.5);e.style.opacity=q;e.style.transform=`translateY(${(1-q)*16}px)`}
}
"""
CO_W, CO_H = 700, 520                                              # design px of the capture box


def callout_html(co, theme, out_html, dur):
    p = co.get("p", {})
    lines = []
    if p.get("kicker"):
        lines.append('<div class="k" id="cl0">%s</div>' % _esc(p["kicker"]))
    if p.get("value") is not None:
        lines.append('<div class="v" id="cv">%s</div>' % _esc(p["value"]))
    if p.get("title"):
        lines.append('<div class="t" id="cl%d">%s</div>' % (len(lines), _esc(p["title"])))
    if p.get("sub"):
        lines.append('<div class="s" id="cl%d">%s</div>' % (len(lines), _esc(p["sub"])))
    ic = '<div class="ic">%s</div>' % _esc(p["icon"]) if p.get("icon") else ""
    body = '<div class="co" id="co"><div class="bar"></div>%s%s</div>' % (ic, "".join(lines))
    cnt = None
    try:
        if p.get("count") is not None:
            cnt = float(p["count"])
    except (TypeError, ValueError):
        cnt = None
    d = dict(p=p, s={}, T=dur, side=co.get("side", "right"), hold=max(0.6, dur - 0.4), count=cnt, unit=p.get("unit", ""),
             deva=bool(p.get("deva_digits")))
    html = (BASE.replace("__GF__", PL.google_fonts_css()).replace("__FACES__", PL.font_faces_css()).replace("__FONT__", PL.FONT_STACK)
            .replace("__VARS__", _vars(theme)).replace("__BODYBG__", "transparent").replace("__CSS__", CALLOUT_CSS).replace("__BODY__", body).replace("__JS__", CALLOUT_JS)
            .replace("__DATA__", json.dumps(d, ensure_ascii=False)).replace("__NOISE__", noise_uri()))
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    open(out_html, "w", encoding="utf-8").write(html)


def callout_frames(co, theme, cache_dir, scale, log=print):
    """RGBA PNG frames of one glass callout (design box CO_W x CO_H at `scale`), cached:
    entry (0.6 s) and exit (0.4 s) every frame, the hold as one frame (+ a gentle float added by
    the compositor).  -> (dir, {"in": n_in, "hold": idx, "out": n_out}) or None (no browser)."""
    import cv2
    dur = co["t1"] - co["t0"]
    key = PL.key_of(VERSION, "callout", co.get("p", {}), co.get("side"), round(dur, 2), theme, scale)
    d = os.path.join(cache_dir, "callouts", key)
    meta = os.path.join(d, "meta.json")
    if os.path.exists(meta):
        return d, json.load(open(meta))
    if not PL.have_browser():
        return None
    html = os.path.join(cache_dir, "html", "callout_%s.html" % key)
    callout_html(co, theme, html, dur)
    n_in, n_out = int(0.6 * PL.FPS), int(0.4 * PL.FPS)
    hold = max(0.6, dur - 0.4)
    times = [k / PL.FPS for k in range(n_in)] + [0.62] + [hold + k / PL.FPS for k in range(n_out)]
    os.makedirs(d, exist_ok=True)
    pg = PL.Page(scale=scale, transparent=True)
    try:
        pg.open(html, ready_timeout=30)
        for k, t in enumerate(times):
            pg.seek(t, 3000)
            im = pg.shot(clip=(0, 0, CO_W, CO_H), alpha=True)
            cv2.imwrite(os.path.join(d, "%03d.png" % k), cv2.cvtColor(im, cv2.COLOR_RGBA2BGRA))
    finally:
        pg.close()
    m = {"in": n_in, "hold": n_in, "out": n_out, "hold_t": hold, "w": CO_W, "h": CO_H}
    json.dump(m, open(meta, "w"))
    return d, m
