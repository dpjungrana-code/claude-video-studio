"""v2 2.5D animated SVG scene engine (tactical dark-digital look): HTML5 + inline SVG + CSS 3D pages
rendered frame-exact by headless Chromium (Playwright) and cached as plates by content hash in
<work>/cache/plates/.  Built for 100 % digital documentaries (project.json "media_mode": "digital_only")
but usable in any project as ordinary beat types.

Every page shares one stage: CSS perspective camera (`perspective(1200px)` + rotateX / rotateY /
dolly per scene, gentle sway), parallax back grid + glowing floor grid, radial accent glow, film
grain (pre-rendered noise tile, shifted per frame), scanlines, vignette and HUD corner brackets.
Animation is computed in `seek(t)` only (no CSS animations, no clock): cubic-bezier easing,
SVG stroke-dashoffset line drawing, neon strokes, typewriter by grapheme (Japanese safe), so frame k
is always the same picture.  Timing ("schedule") lives in Python and is shared by the page and
the SFX cues; beat `cues: {"name": "spoken phrase"}` move a scene's key moment onto the voice.

Scene types (beats[].type) and their p (all optional unless noted; C = beat cues):
  kinetic_text        lines [1-3], kicker, sub, accent em|cr|gd|yl, icon, radar
  marks_spike         value "+15–20", label, kicker, sub                        C: spike
  jlpt_ladder         levels [N5..N1], kicker, title, sub (brand logo badge)    C: n5 n4 n3 n2 n1
  red_card_hazard     yellow [title, sub], red [title, sub], start yellow|red   C: flip
  phone_alarm         title, kicker, rows                                       C: red
  power_off_toggle    rows [alarms], done                                       C: off, alarm
  watch_compare       left/right {title, tag}                                   C: ok, ban
  exam_desk           allowed [{label, icon}], banned [...]                     C: ban
  dokkai_scanner      mode panic|question_first, passage [jp lines], question   C: stop | clue
  dokkai_shikashi_highlight  before {jp, en}, after {jp, en}                    C: swipe, trap, true
  dokkai_tsumari_funnel      lines [jp], summary {jp, en}                       C: collapse
  dokkai_wakedewanai_flip    statement {jp, en}, negated {jp, en}               C: flip
  quiz_hud            stage passage|reveal, sentences [{jp, en}], answer        C: shikashi
  quiz_countdown      from 3, labels                                            C: two, one
  audio_once          title, badge                                              C: rewind
  choice_scan         choices [{jp, en}], keys [{jp, en}]                       C: scan, keys
  shorthand_notepad   sentence, notes [..], options                             C: short, cross
  three_second_rule   question                                                  C: guess, forget
  panic_domino        top / bottom lanes                                        C: reset
  omr_sheet           mode stop|fill, blank, timer                              C: stop
  countdown_72h       hours 72, kanji 50                                        C: cram
  sleep_battery       hours "7–8", from 25                                      C: hours, drink
  survival_checklist  title, sub, items [{text, icon}], locked                  C: i1 .. i5
  chapter_hit         number, kicker, title, sub, jp
  subscribe_outro     (brand assets: logo.png + channel screenshot)             C: mock sub comment goukaku final
Overlay (project.json "overlays"): subscribe_popup -- 3 s lower-third logo + Subscribe + bell (RGBA).

Brand assets (subscribe_outro / subscribe_popup) come from the media folder: logo.png and the
channel-page screenshot (channel_subscribe.png, else the other image there, e.g. Screenshot*.png).
prepare_channel() crops the browser / YouTube search bar off the top (auto-detected edge, ~11.5 %
fallback) and finds the white Subscribe button for the cursor (fallback x 23 %, y 80 % of the card).
Missing files -> a clean vector channel card.  Without Chromium every scene falls back to a v1 card.
"""
import json
import os
import re
import time

from . import plates as PL

VERSION = "svg1"
EM, CR, GD, YL = "#00E676", "#EF4444", "#F59E0B", "#FFD400"


def _esc(s):
    return (str(s if s is not None else "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def H(tpl, **kw):
    """'{{name}}' substitution (CSS / JS braces stay untouched)."""
    for k, v in kw.items():
        tpl = tpl.replace("{{%s}}" % k, str(v))
    return tpl


def _cue(C, name, default, T, lo=0.25):
    v = (C or {}).get(name)
    v = default if v is None else float(v)
    return max(lo, min(T - 0.25, v))


def _acc(name, default="em"):
    return {"em": "var(--em)", "cr": "var(--cr)", "gd": "var(--gd)", "yl": "var(--yl)"}.get(name or default, name)


# ====================================================================== icons (viewBox 0 0 100 100, stroked)
ICONS = {
    "phone": '<rect x="28" y="8" width="44" height="84" rx="9"/><line x1="44" y1="80" x2="56" y2="80"/>',
    "watch": '<rect x="26" y="26" width="48" height="48" rx="12"/><path d="M36 26 L38 8 H62 L64 26 M36 74 L38 92 H62 L64 74"/>',
    "clock": '<circle cx="50" cy="50" r="40"/><path d="M50 26 V50 L66 60"/>',
    "clock_x": '<circle cx="50" cy="50" r="40"/><path d="M50 26 V50 L66 60"/><path d="M12 12 L88 88" style="stroke:var(--cr)"/>',
    "book": '<path d="M50 24 C38 16 22 16 12 20 V82 C22 78 38 78 50 86 C62 78 78 78 88 82 V20 C78 16 62 16 50 24 Z M50 24 V86"/>',
    "brain": '<path d="M48 18 C36 10 20 18 22 32 C10 36 10 54 20 60 C16 74 30 84 42 78 C46 84 48 86 48 86 V18 Z '
             'M52 18 C64 10 80 18 78 32 C90 36 90 54 80 60 C84 74 70 84 58 78 C54 84 52 86 52 86 V18 Z"/>',
    "alert": '<path d="M50 10 L92 86 H8 Z"/><line x1="50" y1="38" x2="50" y2="60"/><circle cx="50" cy="73" r="3" fill="currentColor"/>',
    "target": '<circle cx="50" cy="50" r="40"/><circle cx="50" cy="50" r="24"/><circle cx="50" cy="50" r="7" fill="currentColor"/>',
    "eye": '<path d="M6 50 C22 22 78 22 94 50 C78 78 22 78 6 50 Z"/><circle cx="50" cy="50" r="13"/>',
    "timer": '<circle cx="50" cy="56" r="34"/><path d="M50 56 V36 M40 10 H60 M50 10 V22 M78 26 L84 20"/>',
    "headphones": '<path d="M16 62 V50 C16 30 32 16 50 16 C68 16 84 30 84 50 V62"/><rect x="12" y="58" width="16" height="28" rx="6"/>'
                  '<rect x="72" y="58" width="16" height="28" rx="6"/>',
    "check": '<path d="M18 52 L40 74 L84 28"/>',
    "cross": '<path d="M22 22 L78 78 M78 22 L22 78"/>',
    "lock": '<rect x="20" y="44" width="60" height="44" rx="8"/><path d="M32 44 V32 C32 20 40 12 50 12 C60 12 68 20 68 32 V44"/>',
    "bell": '<path d="M24 70 V46 C24 30 36 20 50 20 C64 20 76 30 76 46 V70 L84 78 H16 Z"/><path d="M42 84 C44 90 56 90 58 84"/>'
            '<line x1="50" y1="12" x2="50" y2="20"/>',
    "power": '<path d="M50 12 V48"/><path d="M30 26 C16 36 12 56 22 72 C32 88 68 88 78 72 C88 56 84 36 70 26"/>',
    "id": '<rect x="8" y="22" width="84" height="56" rx="8"/><circle cx="32" cy="46" r="9"/><path d="M20 66 C22 56 42 56 44 66 M56 40 H80 M56 52 H80 M56 64 H72"/>',
    "voucher": '<path d="M14 10 H66 L86 30 V90 H14 Z M66 10 V30 H86 M28 46 H72 M28 60 H72 M28 74 H56"/>',
    "pencil": '<path d="M20 80 L26 60 L68 18 L82 32 L40 74 Z M26 60 L40 74 M60 26 L74 40"/>',
    "eraser": '<path d="M14 64 L46 32 L86 72 L70 88 H38 Z M30 48 L70 88"/>',
    "pen": '<path d="M24 76 L30 58 L70 18 L82 30 L42 70 Z M24 76 L18 86 M58 30 L76 12"/>',
    "tape": '<rect x="10" y="30" width="80" height="40" rx="18"/><circle cx="34" cy="50" r="10"/><path d="M60 42 H80 M60 58 H80"/>',
    "jacket": '<path d="M34 12 L50 24 L66 12 L88 24 L80 50 L72 46 V90 H28 V46 L20 50 L12 24 Z M50 24 V90"/>',
    "bottle": '<path d="M42 8 H58 V20 C66 26 68 32 68 40 V88 H32 V40 C32 32 34 26 42 20 Z M32 52 H68"/>',
    "bolt": '<path d="M56 8 L22 56 H48 L42 92 L78 42 H52 Z"/>',
    "moon": '<path d="M64 14 C40 16 24 36 26 58 C28 80 48 92 70 86 C52 80 42 62 46 44 C50 28 60 18 64 14 Z"/>',
    "rewind": '<path d="M48 26 L16 50 L48 74 Z M84 26 L52 50 L84 74 Z"/>',
    "play": '<path d="M30 18 L82 50 L30 82 Z"/>',
    "bag": '<path d="M18 36 H82 L76 90 H24 Z M36 36 V26 C36 16 42 10 50 10 C58 10 64 16 64 26 V36"/>',
    "star": '<path d="M50 8 L61 38 L93 38 L67 58 L77 90 L50 70 L23 90 L33 58 L7 38 L39 38 Z"/>',
    "calendar": '<rect x="12" y="18" width="76" height="70" rx="8"/><path d="M12 38 H88 M32 10 V26 M68 10 V26"/>',
    "snack": '<path d="M50 14 C62 14 90 70 86 80 C82 90 18 90 14 80 C10 70 38 14 50 14 Z M34 62 H66 V88 H34 Z"/>',
    "search": '<circle cx="42" cy="42" r="28"/><path d="M62 62 L88 88"/>',
    "note": '<path d="M20 10 H64 L82 28 V90 H20 Z M32 40 H70 M32 54 H70 M32 68 H58"/>',
}


def icon(name, cls="", style=""):
    return '<svg class="ico %s" viewBox="0 0 100 100" style="%s">%s</svg>' % (cls, style, ICONS.get(name, ICONS["star"]))


NINJA = ('<svg viewBox="0 0 200 200" width="100%" height="100%"><defs><radialGradient id="nb" cx="50%" cy="40%" r="60%">'
         '<stop offset="0" stop-color="#1b2a3f"/><stop offset="1" stop-color="#0b1220"/></radialGradient></defs>'
         '<circle cx="100" cy="100" r="96" fill="url(#nb)"/><circle cx="100" cy="104" r="62" fill="#101826"/>'
         '<path d="M38 92 Q100 70 162 92 L160 122 Q100 104 40 122 Z" fill="#00c853"/>'
         '<path d="M150 96 L188 78 L176 104 Z" fill="#00c853"/>'
         '<ellipse cx="78" cy="104" rx="13" ry="8" fill="#fff"/><ellipse cx="122" cy="104" rx="13" ry="8" fill="#fff"/>'
         '<circle cx="80" cy="105" r="4" fill="#0b1220"/><circle cx="120" cy="105" r="4" fill="#0b1220"/></svg>')


# ====================================================================== page skeleton
BASE = r"""<!doctype html><html><head><meta charset="utf-8"><style>
__GF__
__FACES__
:root{__VARS__}
*{box-sizing:border-box}
html,body{margin:0;width:1920px;height:1080px;overflow:hidden;background:__BODYBG__;color:var(--tx);font-family:__FONT__;
  -webkit-font-smoothing:antialiased;text-rendering:geometricPrecision}
.abs{position:absolute}
#glow0{position:absolute;inset:0;background:radial-gradient(ellipse 62% 55% at 50% 40%,var(--bgGlow),rgba(0,0,0,0) 72%)}
#world{position:absolute;inset:0;perspective:1200px;perspective-origin:50% 42%;overflow:hidden}
#cam{position:absolute;inset:0;transform-style:preserve-3d}
.ly{position:absolute;inset:0;transform-style:preserve-3d}
#back{position:absolute;left:-70%;top:-70%;width:240%;height:240%;transform:translateZ(-760px);opacity:.9;
  background-image:linear-gradient(var(--grid) 2px,transparent 2px),linear-gradient(90deg,var(--grid) 2px,transparent 2px),
  linear-gradient(var(--grid2) 1px,transparent 1px),linear-gradient(90deg,var(--grid2) 1px,transparent 1px);
  background-size:320px 320px,320px 320px,64px 64px,64px 64px}
#floor{position:absolute;left:-150%;width:400%;top:74%;height:150%;transform-origin:50% 0;transform:rotateX(80deg);
  background-image:linear-gradient(var(--gridF) 2px,transparent 2px),linear-gradient(90deg,var(--gridF) 2px,transparent 2px);
  background-size:150px 150px;-webkit-mask-image:linear-gradient(#000 0%,rgba(0,0,0,.6) 25%,transparent 62%)}
#horizon{position:absolute;left:0;right:0;top:74%;height:2px;background:linear-gradient(90deg,transparent,var(--em),transparent);opacity:.35}
.vig{position:absolute;inset:0;pointer-events:none;background:radial-gradient(ellipse 80% 74% at 50% 46%,rgba(0,0,0,0) 50%,rgba(0,0,0,.66) 100%)}
.scan{position:absolute;inset:0;pointer-events:none;background:repeating-linear-gradient(0deg,rgba(255,255,255,.024) 0 1px,transparent 1px 4px)}
#grain{position:absolute;left:-256px;top:-256px;width:2432px;height:1592px;background-image:url(__NOISE__);background-size:256px 256px;opacity:.5;pointer-events:none}
#hud{position:absolute;inset:0;pointer-events:none;color:var(--dim)}
#hud .cn{position:absolute;width:44px;height:44px;border:3px solid rgba(148,163,184,.42)}
#hud .tl{left:34px;top:34px;border-right:none;border-bottom:none}#hud .tr{right:34px;top:34px;border-left:none;border-bottom:none}
#hud .bl{left:34px;bottom:34px;border-right:none;border-top:none}#hud .br{right:34px;bottom:34px;border-left:none;border-top:none}
#hud .hl{position:absolute;left:96px;top:44px;font:600 20px 'JetBrains Mono',Menlo,monospace;letter-spacing:.18em;opacity:.8;display:flex;gap:14px;align-items:center}
#hud .hr{position:absolute;right:96px;top:44px;font:600 20px 'JetBrains Mono',Menlo,monospace;letter-spacing:.14em;opacity:.7}
#hud .hb{position:absolute;left:96px;bottom:42px;font:500 18px 'JetBrains Mono',Menlo,monospace;letter-spacing:.14em;opacity:.55}
#hud .rec{width:12px;height:12px;border-radius:50%;background:var(--cr);box-shadow:0 0 12px var(--cr)}
.mono{font-family:'JetBrains Mono',Menlo,monospace}
.jp{font-family:'Noto Sans JP','Hiragino Sans','Hiragino Kaku Gothic ProN','Noto Sans CJK JP',sans-serif}
.glass{background:linear-gradient(150deg,rgba(255,255,255,.09),rgba(255,255,255,.025));border:1.5px solid rgba(255,255,255,.14);
  border-radius:28px;box-shadow:0 40px 90px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.12)}
.kick{font:700 26px 'JetBrains Mono',Menlo,monospace;letter-spacing:.3em;text-transform:uppercase;color:var(--em)}
.ico{fill:none;stroke:currentColor;stroke-width:6;stroke-linecap:round;stroke-linejoin:round;overflow:visible}
.tag{display:inline-flex;align-items:center;gap:12px;padding:10px 22px;border-radius:999px;font:800 26px __FONT__;letter-spacing:.12em;
  text-transform:uppercase;border:2px solid currentColor;background:rgba(7,11,20,.6)}
.ring{position:absolute;border-radius:50%;border:4px solid var(--em);left:0;top:0;width:200px;height:200px;opacity:0;pointer-events:none}
.neon{filter:drop-shadow(0 0 10px currentColor)}
__CSS__
</style></head><body>
<div id="glow0"></div>
<div id="world"><div id="cam"><div class="ly" id="bgL"><div id="back"></div>__FLOOR__</div>__BODY__</div></div>
<div id="hud"><i class="cn tl"></i><i class="cn tr"></i><i class="cn bl"></i><i class="cn br"></i>
<div class="hl"><span class="rec" id="rec"></span><span>__HUDL__</span></div><div class="hr" id="hudR"></div><div class="hb">__HUDB__</div></div>
<div class="scan"></div><div id="grain"></div><div class="vig"></div>
<script>
const D=__DATA__; const p=D.p, S=D.s, T=D.T, C=D.C||{}, A=D.A||{};
const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x)), lerp=(a,b,u)=>a+(b-a)*u;
function bezier(x1,y1,x2,y2){const cx=3*x1,bx=3*(x2-x1)-cx,ax=1-cx-bx,cy=3*y1,by=3*(y2-y1)-cy,ay=1-cy-by;
  const sx=t=>((ax*t+bx)*t+cx)*t, sy=t=>((ay*t+by)*t+cy)*t, ds=t=>(3*ax*t+2*bx)*t+cx;
  return u=>{if(u<=0)return 0;if(u>=1)return 1;let t=u;for(let i=0;i<10;i++){const d=sx(t)-u;if(Math.abs(d)<1e-6)break;const q=ds(t);if(Math.abs(q)<1e-6)break;t-=d/q}
    t=clamp(t);return sy(t)}}
const E={out:bezier(.16,1,.3,1),inout:bezier(.65,0,.35,1),in:bezier(.55,0,1,.45),back:bezier(.34,1.56,.64,1),
  soft:bezier(.25,.1,.25,1),snap:bezier(.2,.9,.1,1),slam:bezier(.5,0,.75,0),lin:u=>u};
const P=(t,t0,d,e='out')=>E[e](clamp((t-t0)/Math.max(d,1e-4)));
const V=(t,t0,d,e='out')=>Math.abs(P(t,t0,d,e)-P(t-1/24,t0,d,e))*24;
const $=id=>document.getElementById(id);
function rng(seed){let s=(seed*2654435761)>>>0||1;return ()=>{s^=s<<13;s>>>=0;s^=s>>>17;s^=s<<5;s>>>=0;return (s%1000003)/1000003}}
const SEG=(typeof Intl!=='undefined'&&Intl.Segmenter)?new Intl.Segmenter('ja',{granularity:'grapheme'}):null;
const graph=s=>SEG?Array.from(SEG.segment(String(s)),x=>x.segment):Array.from(String(s));
function op(el,v){if(el)el.style.opacity=v}
function tf(el,s){if(el)el.style.transform=s}
function mblur(el,v,k=1.4,cap=12){if(el)el.style.filter=v>0.05?`blur(${Math.min(cap,v*k).toFixed(2)}px)`:'none'}
function dash(el){if(!el)return;const L=el.getTotalLength()+2;el.style.strokeDasharray=L+' '+L;el._L=L;el.style.strokeDashoffset=L}
function draw(el,u){if(el&&el._L!=null)el.style.strokeDashoffset=el._L*(1-clamp(u))}
function fit(el,maxW,min){if(!el)return;let fs=parseFloat(getComputedStyle(el).fontSize);let n=0;
  while(el.scrollWidth>maxW&&fs>(min||22)&&n++<80){fs-=2;el.style.fontSize=fs+'px'}}
function shk(t,t0,amp,d){if(t<t0||t>t0+d)return [0,0];const k=1-(t-t0)/d;return [Math.sin((t-t0)*97)*amp*k,Math.cos((t-t0)*83)*amp*k*0.6]}
function wave(el,t,t0,period,maxS){if(!el)return;let dt=t-t0;if(dt<0){el.style.opacity=0;return}
  if(period)dt=dt%period;const u=clamp(dt/(period||1.0));el.style.transform=`translate(-50%,-50%) scale(${0.15+u*maxS})`;el.style.opacity=(1-u)*0.9}
function typ(el,str,u){if(!el)return;const g=graph(str);el.textContent=g.slice(0,Math.round(clamp(u)*g.length)).join('')}
function pad(n,k){return String(Math.max(0,Math.floor(n))).padStart(k||2,'0')}
const CAM=D.cam||{};
function camT(t){const u=P(t,0,T,'inout');const g=k=>{const v=CAM[k];return v?lerp(v[0],v[1],u):0};const sw=CAM.sway==null?1:CAM.sway;
  return `translate3d(${g('x')}px,${g('y')}px,${g('z')}px) rotateX(${g('rx')+0.7*sw*Math.sin(t*0.5)}deg) rotateY(${g('ry')+1.0*sw*Math.sin(t*0.37+1)}deg)`}
function base(t){const c=$('cam');c.style.transform=window.camX?camX(t):camT(t);
  const f=Math.round(t*24),r=rng(f*7+3);$('grain').style.transform=`translate(${Math.floor(r()*256)}px,${Math.floor(r()*256)}px)`;
  const fl=$('floor');if(fl)fl.style.backgroundPosition=`0 ${(t*(D.flow||40))%150}px`;
  $('hudR').textContent='T+'+pad(t/60)+':'+pad(t%60)+'.'+Math.floor((t*10)%10)+' · '+(D.hudr||'24 FPS');
  $('rec').style.opacity=(Math.floor(t*2)%2===0)?1:0.25}
__JS__
const FACES=['800 40px Montserrat','900 40px Montserrat','700 40px Montserrat','700 40px Inter','800 40px Inter',
  '700 40px "JetBrains Mono"','900 40px "Noto Sans JP"','700 40px "Noto Sans JP"'];
async function boot(){try{
  const tm=ms=>new Promise(r=>setTimeout(r,ms));
  await Promise.race([Promise.all(FACES.map(f=>document.fonts.load(f,'Aa0 しかしつまり漢字合格').catch(()=>0))),tm(8000)]);
  await Promise.race([document.fonts.ready,tm(4000)]);
  await Promise.all([...document.images].map(i=>i.decode().catch(()=>0)));
  document.querySelectorAll('[data-draw]').forEach(dash);
  if(window.setup)setup(); seek(0); window.__ready=true}catch(e){window.__failed=String(e&&e.stack||e)}}
window.addEventListener('load',()=>setTimeout(boot,60));
setTimeout(()=>{if(!window.__ready){try{if(window.setup)setup();seek(0)}catch(e){};window.__ready=true}},20000);
</script></body></html>"""

_NOISE = {}


def noise_uri():
    """256x256 light film-grain tile (alpha 0-34) as a data URI (shifted per frame: grain moves)."""
    if "u" not in _NOISE:
        import base64
        import cv2
        import numpy as np
        rng = np.random.RandomState(29)
        a = cv2.GaussianBlur(rng.rand(256, 256).astype(np.float32), (0, 0), 0.6)
        a = (a - a.min()) / (np.ptp(a) + 1e-6)
        alpha = np.clip(np.abs(a - 0.5) * 2 * 34, 0, 34).astype(np.uint8)
        lum = np.where(a > 0.5, 235, 10).astype(np.uint8)
        im = np.dstack([lum, lum, lum, alpha])
        ok, buf = cv2.imencode(".png", im)
        _NOISE["u"] = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()
    return _NOISE["u"]


def _rgba(hx, a):
    hx = hx.lstrip("#")
    if len(hx) != 6:
        return "rgba(0,230,118,%.3f)" % a
    return "rgba(%d,%d,%d,%.3f)" % (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), a)


def palette(theme):
    """Theme (kit.audio_genres THEMES + project 'theme' overrides) -> the stage CSS variables."""
    th = theme or {}
    em = th.get("accent", EM) if str(th.get("accent", "")).startswith("#") else EM
    m = dict(bg=th.get("bg0", "#070B14"), bg1=th.get("bg1", "#0F172A"), em=em, cr=th.get("alert", CR), gd=th.get("gold", GD),
             yl=th.get("hl", YL) if str(th.get("hl", "")).startswith("#") else YL, tx=th.get("text", "#F1F5F9"),
             dim=th.get("dim", "#94A3B8"), panel=th.get("panel", "#0B1222"),
             grid="rgba(148,163,184,.075)", grid2="rgba(148,163,184,.035)", gridF=_rgba(em, 0.16),
             bgGlow=_rgba(em, 0.075), emS=_rgba(em, 0.35), crS=_rgba(th.get("alert", CR), 0.35))
    return "".join("--%s:%s;" % kv for kv in m.items())


# ====================================================================== shared fragments
def word_card(cid, jp, romaji, meaning, color="var(--em)"):
    return H('<div class="wcard glass" id="{{id}}"><div class="wk mono">SIGNAL WORD</div><div class="wj jp" style="color:{{c}}">{{jp}}</div>'
             '<div class="wr">{{ro}}</div><div class="wm">{{me}}</div></div>', id=cid, c=color, jp=_esc(jp), ro=_esc(romaji),
             me=_esc(meaning))


WCARD_CSS = """
.wcard{position:absolute;left:560px;top:150px;width:800px;padding:44px 50px 46px;text-align:center;transform-origin:50% 50%}
.wcard .wk{font-size:24px;letter-spacing:.42em;color:var(--dim)}
.wcard .wj{font-size:190px;font-weight:900;line-height:1.1;margin-top:8px;text-shadow:0 0 40px currentColor}
.wcard .wr{font-size:54px;font-weight:900;letter-spacing:.18em;margin-top:6px}
.wcard .wm{font-size:40px;font-weight:700;color:var(--dim);margin-top:10px;letter-spacing:.06em}
"""
WCARD_JS = """
function wcard(t,id,t1,chip){const c=$(id);const a=P(t,0.05,0.7,'back'),k=P(t,t1-0.5,0.8,'inout');
  const x=lerp(0,chip[0],k),y=lerp(0,chip[1],k),s=lerp(1,chip[2],k);
  tf(c,`translate(${x}px,${y+(1-a)*90}px) scale(${s*(0.9+0.1*a)}) rotateX(${(1-a)*20}deg)`);op(c,clamp(t*5));mblur(c,V(t,0.05,0.7,'back')*0.8)}
"""


# ====================================================================== templates
# each: (p, T, C, A) -> (body, css, js, schedule, data, cues).  C = beat cues (local s), A = assets.
def t_kinetic_text(p, T, C, A):
    lines = [str(x) for x in (p.get("lines") or [p.get("title", "")])][:3]
    acc = _acc(p.get("accent"))
    s = dict(lines=[0.22 + k * 0.32 for k in range(len(lines))], kick=0.08, sub=0.3 + len(lines) * 0.32)
    ic = p.get("icon")
    left = 640 if (ic or p.get("radar")) else 150
    body = ['<div class="ly" style="transform:translateZ(-120px)"><div class="abs radar" id="rad">'
            '<div class="rr r1"></div><div class="rr r2"></div><div class="rr r3"></div><div class="sweep" id="sw"></div>'
            '<div class="ring" id="rg1"></div><div class="ring" id="rg2"></div></div></div>' if (ic or p.get("radar")) else "",
            '<div class="ly">']
    if ic:
        body.append('<div class="abs icw" id="icw" style="color:%s">%s</div>' % (acc, icon(ic, "neon")))
    body.append('<div class="abs tx" id="tx" style="left:%dpx"><div class="kick" id="kk" style="color:%s">%s</div>' % (
        left, acc, _esc(p.get("kicker", ""))))
    for k, ln in enumerate(lines):
        body.append('<div class="ln" id="l%d"%s>%s</div>' % (k, ' style="color:%s"' % acc if k == len(lines) - 1 else "", _esc(ln)))
    body.append('<div class="bar" id="bar" style="background:%s;box-shadow:0 0 24px %s"></div><div class="sub" id="sub">%s</div></div></div>'
                % (acc, acc, _esc(p.get("sub", ""))))
    css = """
.radar{left:330px;top:440px;width:0;height:0}
.rr{position:absolute;border:2px solid var(--emS);border-radius:50%;transform:translate(-50%,-50%)}
.r1{width:300px;height:300px}.r2{width:540px;height:540px;opacity:.6}.r3{width:780px;height:780px;opacity:.35}
.sweep{position:absolute;width:780px;height:780px;transform:translate(-50%,-50%);border-radius:50%;
  background:conic-gradient(from 0deg,rgba(0,0,0,0) 0deg,rgba(0,0,0,0) 300deg,var(--emS) 356deg,rgba(0,0,0,0) 360deg)}
.icw{left:200px;top:310px;width:260px;height:260px}.icw svg{width:260px;height:260px;stroke-width:5}
.tx{top:250px;right:120px}
.ln{font-size:124px;font-weight:900;line-height:1.04;letter-spacing:-.01em;text-transform:uppercase;white-space:nowrap;transform-origin:0 60%}
.bar{height:8px;width:0;margin:30px 0 22px;border-radius:4px}
.sub{font-size:40px;font-weight:600;color:var(--dim)}
"""
    js = """
function setup(){for(let k=0;$('l'+k);k++)fit($('l'+k),1920-%d-120,54); fit($('sub'),1920-%d-140,26)}
function seek(t){base(t);
  const sw=$('sw'); if(sw){tf(sw,`translate(-50%%,-50%%) rotate(${t*150}deg)`); wave($('rg1'),t,0.2,1.6,3.6); wave($('rg2'),t,1.0,1.6,3.6);
    tf($('rad'),`scale(${0.7+0.3*P(t,0,0.8,'out')})`); op($('rad'),P(t,0,0.6))}
  const ic=$('icw'); if(ic){const a=P(t,0.05,0.6,'back'); tf(ic,`scale(${a}) rotate(${(1-a)*-30}deg)`); op(ic,clamp(t*6))}
  op($('kk'),P(t,S.kick,0.4)); tf($('kk'),`translateX(${(1-P(t,S.kick,0.6))*-40}px)`);
  S.lines.forEach((t0,k)=>{const e=$('l'+k),u=P(t,t0,0.42,'snap');op(e,clamp((t-t0)*8));
    const g=t>t0&&t<t0+0.14?(1-(t-t0)/0.14):0;
    tf(e,`translateX(${(1-u)*-70}px) scale(${lerp(1.35,1,u)})`);mblur(e,V(t,t0,0.42,'snap')*0.7);
    e.style.textShadow=g>0?`${-10*g}px 0 rgba(239,68,68,.85),${10*g}px 0 rgba(0,230,118,.85)`:'0 10px 40px rgba(0,0,0,.5)'});
  $('bar').style.width=(P(t,S.lines[S.lines.length-1]+0.1,0.7,'inout')*420)+'px';
  op($('sub'),P(t,S.sub,0.5));
}
""" % (left, left)
    cues = [(0.05, "whoosh"), (s["lines"][-1] + 0.05, "hit")]
    if p.get("radar") or ic:
        cues.append((0.25, "radar_ping"))
    return "".join(body), css, js, s, {}, cues


def t_marks_spike(p, T, C, A):
    sp = _cue(C, "spike", 0.42 * T, T, 1.2)
    s = dict(spike=sp, draw0=0.3)
    body = H("""<div class="ly" style="transform:translateZ(-60px)"><div class="abs chart glass" id="ch">
<div class="kick" id="kk">{{kick}}</div>
<svg width="1000" height="520" viewBox="0 0 1000 520" class="abs" style="left:40px;top:80px;overflow:visible">
 <g stroke="rgba(148,163,184,.14)" stroke-width="2">{{grid}}</g>
 <text x="0" y="505" class="ax">START</text><text x="880" y="505" class="ax">EXAM DAY</text>
 <defs><linearGradient id="fa" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="var(--em)" stop-opacity=".35"/><stop offset="1" stop-color="var(--em)" stop-opacity="0"/></linearGradient></defs>
 <path id="area" d="{{area}}" fill="url(#fa)" opacity="0"/>
 <path id="flat" data-draw d="{{flat}}" fill="none" stroke="var(--dim)" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
 <path id="spk" data-draw d="{{spk}}" fill="none" stroke="var(--em)" stroke-width="9" stroke-linecap="round" stroke-linejoin="round" class="neon" style="color:var(--em)"/>
 <circle id="hd" cx="960" cy="40" r="14" fill="#fff" opacity="0"/>
</svg>
<div class="ring" id="rg" style="left:1000px;top:120px"></div></div></div>
<div class="ly"><div class="abs big" id="big"><div class="bv" id="bv">{{val}}</div><div class="bl" id="bl">{{lab}}</div><div class="bs" id="bs">{{sub}}</div></div></div>
""", kick=_esc(p.get("kicker", "ONE READING TRICK")), val=_esc(p.get("value", "+15–20")), lab=_esc(p.get("label", "MARKS")),
             sub=_esc(p.get("sub", "")),
             grid="".join('<line x1="0" y1="%d" x2="1000" y2="%d"/>' % (y, y) for y in range(40, 500, 92)) +
                  "".join('<line x1="%d" y1="0" x2="%d" y2="480"/>' % (x, x) for x in range(0, 1001, 125)),
             flat="M0 400 L90 392 L170 404 L250 386 L330 398 L410 380 L490 394 L570 376 L650 388 L730 372",
             spk="M730 372 L790 300 L850 210 L905 110 L960 40",
             area="M0 400 L90 392 L170 404 L250 386 L330 398 L410 380 L490 394 L570 376 L650 388 L730 372 L790 300 L850 210 L905 110 L960 40 L960 480 L0 480 Z")
    css = """
.chart{left:110px;top:170px;width:1080px;height:640px}
.chart .kick{position:absolute;left:44px;top:34px}
.ax{fill:var(--dim);font:600 20px 'JetBrains Mono',monospace;letter-spacing:.12em}
.big{left:1210px;top:250px;width:640px}
.bv{font-size:190px;font-weight:900;line-height:1;color:var(--em);text-shadow:0 0 50px var(--emS);white-space:nowrap;transform-origin:0 70%}
.bl{font-size:96px;font-weight:900;letter-spacing:.08em;margin-top:6px}
.bs{font-size:36px;font-weight:600;color:var(--dim);margin-top:18px;max-width:600px}
"""
    js = """
function setup(){fit($('bv'),640,80)}
function seek(t){base(t);
  const a=P(t,0,0.7,'out'); tf($('ch'),`translateY(${(1-a)*80}px) rotateY(${lerp(14,6,a)}deg) rotateX(4deg)`); op($('ch'),clamp(t*5));
  draw($('flat'),P(t,S.draw0,Math.max(0.6,S.spike-S.draw0-0.1),'soft')); draw($('spk'),P(t,S.spike,0.32,'snap'));
  op($('area'),0.9*P(t,S.spike+0.2,0.6)); op($('hd'),t>S.spike+0.3?1:0); wave($('rg'),t,S.spike+0.3,1.4,3);
  const b=P(t,S.spike+0.25,0.45,'back'); tf($('bv'),`scale(${lerp(0.4,1,b)})`); op($('bv'),clamp((t-S.spike-0.25)*6));
  mblur($('bv'),V(t,S.spike+0.25,0.45,'back')*0.5);
  op($('bl'),P(t,S.spike+0.45,0.5)); tf($('bl'),`translateY(${(1-P(t,S.spike+0.45,0.6))*30}px)`); op($('bs'),P(t,S.spike+0.8,0.6));
}
"""
    cues = [(0.05, "whoosh"), (max(0.1, sp - 1.6), "riser"), (sp + 0.25, "hit"), (sp + 0.3, "radar_ping")]
    return body, css, js, s, {}, cues


def t_jlpt_ladder(p, T, C, A):
    lv = p.get("levels") or ["N5", "N4", "N3", "N2", "N1"]
    sub = p.get("level_subs") or ["Beginner", "Elementary", "Intermediate", "Upper-intermediate", "Advanced"]
    s = dict(lv=[_cue(C, l.lower(), 0.9 + k * 0.5, T) for k, l in enumerate(lv)])
    logo = A.get("logo")
    lg = ('<img src="%s">' % logo) if logo else NINJA
    steps = "".join(H('<div class="st" id="st{{k}}" style="left:{{x}}px;top:{{y}}px"><div class="sl">{{l}}</div><div class="ss">{{s}}</div>'
                      '<div class="sg"></div></div>', k=k, x=900 + k * 150, y=700 - k * 128, l=_esc(l), s=_esc(sub[k] if k < len(sub) else ""))
                    for k, l in enumerate(lv))
    body = H("""<div class="ly" style="transform:translateZ(-40px)"><div class="abs badge" id="bd"><div class="lg">{{lg}}</div>
<svg class="abs" width="420" height="420" viewBox="0 0 420 420" style="left:-30px;top:-30px"><circle id="orb" cx="210" cy="210" r="196" fill="none"
 stroke="var(--em)" stroke-width="4" stroke-dasharray="18 14" opacity=".8"/></svg></div>
<div class="abs nm" id="nm"><div class="kick" id="kk">{{kick}}</div><div class="nt" id="nt">{{title}}</div><div class="nh mono" id="nh">{{handle}}</div></div></div>
<div class="ly" style="transform:translateZ(30px)">{{steps}}</div>""", lg=lg, kick=_esc(p.get("kicker", "WELCOME BACK")),
             title=_esc(p.get("title") or A.get("name", "")), handle=_esc(p.get("sub") or A.get("handle", "")), steps=steps)
    css = """
.badge{left:170px;top:170px;width:360px;height:360px}
.lg{position:absolute;inset:0;border-radius:50%;overflow:hidden;box-shadow:0 0 0 6px rgba(0,230,118,.25),0 30px 80px rgba(0,0,0,.6);background:#0b1220}
.lg img{width:100%;height:100%;object-fit:cover}
.nm{left:120px;top:590px;width:700px}
.nt{font-size:56px;font-weight:900;line-height:1.1;margin-top:12px}
.nh{font-size:30px;color:var(--em);margin-top:10px;letter-spacing:.06em}
.st{position:absolute;width:560px;height:104px;border-radius:18px;transform:skewX(-14deg);border:2px solid rgba(148,163,184,.28);
  background:linear-gradient(90deg,rgba(15,23,42,.92),rgba(15,23,42,.6));display:flex;align-items:center;gap:26px;padding:0 34px}
.sl{font-size:64px;font-weight:900;transform:skewX(14deg);width:120px}
.ss{font-size:28px;font-weight:700;color:var(--dim);transform:skewX(14deg);letter-spacing:.06em;text-transform:uppercase}
.sg{position:absolute;inset:-2px;border-radius:18px;border:3px solid var(--em);box-shadow:0 0 30px var(--emS),inset 0 0 30px var(--emS);opacity:0}
"""
    js = """
function seek(t){base(t);
  const a=P(t,0,0.7,'back'); tf($('bd'),`scale(${0.6+0.4*a}) rotateY(${(1-a)*40}deg)`); op($('bd'),clamp(t*5));
  tf($('orb'),`rotate(${t*30}deg)`); $('orb').style.transformOrigin='210px 210px';
  op($('kk'),P(t,0.2,0.5)); op($('nt'),P(t,0.35,0.5)); tf($('nt'),`translateY(${(1-P(t,0.35,0.6))*30}px)`); op($('nh'),P(t,0.55,0.5));
  S.lv.forEach((t0,k)=>{const e=$('st'+k);const q=P(t,0.15+k*0.1,0.6,'out');const on=P(t,t0,0.35,'back');
    op(e,q); tf(e,`skewX(-14deg) translateX(${(1-q)*120}px) translateY(${-14*on}px)`);
    op(e.querySelector('.sg'),on); e.querySelector('.sl').style.color=on>0.5?'var(--em)':'var(--tx)';
    e.querySelector('.sl').style.textShadow=on>0.5?'0 0 24px var(--emS)':'none'});
}
"""
    camd = dict(rx=[6, 2], ry=[-8, 6], z=[0, 60])
    cues = [(0.1, "whoosh")] + [(x, "node") for x in s["lv"]]
    return body, css, js, s, dict(cam=camd), cues


def t_red_card_hazard(p, T, C, A):
    y = p.get("yellow") or ["YELLOW CARD", "WARNING"]
    r = p.get("red") or ["RED CARD", "INSTANT DISQUALIFICATION"]
    red_first = p.get("start") == "red"
    fl = 0.25 if red_first else _cue(C, "flip", 0.48 * T, T, 0.9)
    s = dict(flip=fl, red_first=red_first, slam=fl + 0.42)
    shards = "".join('<polygon class="shd" id="sh%d" points="%s" fill="#b91c1c" stroke="#fecaca" stroke-width="2"/>' % (k, pts)
                     for k, pts in enumerate(["0,0 60,8 30,50", "0,0 50,-10 40,40", "0,0 -40,20 20,46", "0,0 44,30 -10,40",
                                              "0,0 -50,-6 -20,40", "0,0 30,-40 46,10"]))
    body = H("""<div class="ly" style="transform:translateZ(-200px)"><div class="ring" id="w1" style="left:960px;top:450px;border-color:var(--cr)"></div>
<div class="ring" id="w2" style="left:960px;top:450px;border-color:var(--cr)"></div><div class="ring" id="w3" style="left:960px;top:450px;border-color:var(--cr)"></div></div>
<div class="ly"><div class="abs side mono" id="sl"><div class="kick" style="color:var(--yl)">PROCTOR CARD 01</div><div class="sv" style="color:var(--yl)">WARNING</div></div>
<div class="abs side sr mono" id="sr"><div class="kick" style="color:var(--cr)">PROCTOR CARD 02</div><div class="sv" style="color:var(--cr)">OUT</div></div>
<div class="abs cw" id="cw"><div class="card" id="cd">
 <div class="face fy"><div class="ci">{{warn}}</div><div class="ct">{{y0}}</div><div class="cs">{{y1}}</div></div>
 <div class="face fr"><div class="ci">{{stop}}</div><div class="ct">{{r0}}</div><div class="cs">{{r1}}</div>
  <svg class="abs crk" viewBox="0 0 440 620" preserveAspectRatio="none"><path id="k1" data-draw d="M220 0 L236 120 L196 200 L250 310 L210 420 L240 620" /><path id="k2" data-draw d="M236 120 L330 150 L440 130"/>
  <path id="k3" data-draw d="M196 200 L90 250 L0 236"/><path id="k4" data-draw d="M250 310 L360 380 L410 470"/><path id="k5" data-draw d="M210 420 L110 470 L40 600"/></svg></div>
</div></div>
<svg class="abs" width="1920" height="1080" style="left:0;top:0;overflow:visible"><g transform="translate(960 400)">{{shards}}</g></svg>
<div class="abs dq" id="dq"><div class="dqt">{{r1}}</div></div></div>
<div class="abs flash" id="fl"></div>""", warn=icon("alert"), stop=icon("cross"), y0=_esc(y[0]), y1=_esc(y[1] if len(y) > 1 else ""),
             r0=_esc(r[0]), r1=_esc(r[1] if len(r) > 1 else ""), shards=shards)
    css = """
.cw{left:760px;top:118px;width:400px;height:564px;perspective:1400px}
.card{position:absolute;inset:0;transform-style:preserve-3d}
.face{position:absolute;inset:0;border-radius:30px;backface-visibility:hidden;display:flex;flex-direction:column;align-items:center;justify-content:center;
  text-align:center;padding:30px;box-shadow:0 50px 100px rgba(0,0,0,.6)}
.fy{background:linear-gradient(155deg,#fde047,#eab308 60%,#ca8a04);color:#1c1405}
.fr{background:linear-gradient(155deg,#f87171,#dc2626 55%,#7f1d1d);color:#fff;transform:rotateY(180deg)}
.ci svg{width:150px;height:150px;stroke-width:8}
.ct{font-size:62px;font-weight:900;line-height:1.05;margin-top:24px}
.cs{font-size:30px;font-weight:800;letter-spacing:.08em;margin-top:16px;opacity:.85;text-transform:uppercase}
.crk{left:0;top:0;width:100%;height:100%;fill:none;stroke:#fff5f5;stroke-width:5;stroke-linecap:round;opacity:.9}
.side{left:150px;top:330px;width:460px}.sr{left:auto;right:150px;text-align:right}
.sv{font:900 92px Montserrat,Inter,sans-serif;letter-spacing:.04em;margin-top:10px}
.dq{left:0;right:0;top:718px;text-align:center}
.dqt{display:inline-block;font-size:48px;font-weight:900;letter-spacing:.08em;color:#fff;background:var(--cr);padding:10px 34px;border-radius:14px;
  box-shadow:0 0 40px var(--crS)}
.flash{inset:0;background:radial-gradient(ellipse at 50% 45%,rgba(239,68,68,.55),rgba(239,68,68,0) 70%);opacity:0;pointer-events:none}
.shd{opacity:0}
"""
    js = """
let SH=[];function setup(){SH=[...document.querySelectorAll('.shd')].map((e,k)=>({e,a:k*1.047+0.4,r:rng(k+5)}))}
function seek(t){base(t);
  const fl=S.flip; const a=P(t,0,0.6,'back');
  let ry=S.red_first?180:0, z=0;
  if(!S.red_first){ const u=P(t,fl,0.45,'back'); ry=lerp(0,180,u); z=180*Math.sin(Math.PI*clamp((t-fl)/0.45)) }
  else { const u=P(t,0.05,0.5,'snap'); z=lerp(500,0,u) }
  const [sx,sy]=shk(t,S.slam-0.05,22,0.4);
  tf($('cd'),`translateZ(${z}px) rotateY(${ry+6*Math.sin(t*1.1)}deg) rotateX(${4*Math.sin(t*0.8)}deg) scale(${0.85+0.15*a})`);
  tf($('cw'),`translate(${sx}px,${sy}px)`); op($('cw'),clamp(t*6));
  ['k1','k2','k3','k4','k5'].forEach((k,i)=>draw($(k),P(t,S.slam+i*0.04,0.22,'snap')));
  SH.forEach(o=>{const u=P(t,S.slam,0.9,'out');const d=40+260*u;op(o.e,t>S.slam?(1-u):0);
    tf(o.e,`translate(${Math.cos(o.a)*d*1.4}px,${Math.sin(o.a)*d}px) rotate(${u*240*(o.r()>.5?1:-1)}deg)`)});
  wave($('w1'),t,S.slam,0,5.5); wave($('w2'),t,S.slam+0.25,0,5.5); wave($('w3'),t,S.slam+0.9,1.5,5);
  op($('fl'),t>S.slam?0.9*Math.max(0,1-(t-S.slam)/0.5):0);
  op($('sl'),S.red_first?0:P(t,0.25,0.5)*(1-0.6*P(t,fl,0.4))); tf($('sl'),`translateX(${(1-P(t,0.25,0.6))*-60}px)`);
  op($('sr'),P(t,S.slam,0.4)); tf($('sr'),`translateX(${(1-P(t,S.slam,0.5))*60}px)`);
  const q=P(t,S.slam+0.2,0.4,'back'); op($('dq'),clamp((t-S.slam-0.2)*6)); tf($('dq'),`scale(${lerp(1.6,1,q)})`);
}
"""
    cues = [(max(0.0, fl - 0.08), "whoosh"), (s["slam"], "card_slam"), (s["slam"] + 0.03, "glass_crack"), (s["slam"] + 0.2, "reveal")]
    return body, css, js, s, dict(cam=dict(rx=[3, 1], ry=[-4, 4], z=[0, 40])), cues


def t_phone_alarm(p, T, C, A):
    red = _cue(C, "red", 0.62 * T, T, 1.5)
    bursts = [x for x in (0.25, 1.4, 2.6, 3.8, 5.0, 6.2) if x < red - 0.2] or [0.25]
    s = dict(red=red, bursts=bursts, alarm=min(red - 0.4, max(1.0, 0.33 * T)))
    rows = p.get("rows") or ["Vibrates in your pocket", "Alarm rings inside your bag"]
    rr = "".join('<div class="rw" id="rw%d"><span class="rx">%s</span>%s</div>' % (k, icon("alert"), _esc(x)) for k, x in enumerate(rows))
    body = H("""<div class="ly" style="transform:translateZ(-160px)"><div class="ring" id="w0" style="left:600px;top:420px;border-color:var(--cr)"></div>
<div class="ring" id="w1" style="left:600px;top:420px;border-color:var(--cr)"></div><div class="ring" id="w2" style="left:600px;top:420px;border-color:var(--cr)"></div></div>
<div class="ly"><div class="abs bag" id="bag"><svg viewBox="0 0 520 460" width="520" height="460"><path d="M60 140 H460 L430 440 H90 Z" fill="#1e293b" stroke="#475569" stroke-width="6"/>
<path d="M170 140 V96 C170 50 210 24 260 24 C310 24 350 50 350 96 V140" fill="none" stroke="#475569" stroke-width="14"/>
<path d="M60 140 H460 L452 200 H68 Z" fill="#0f172a"/></svg></div>
<div class="abs ph" id="ph"><div class="scr" id="scr"><div class="bz mono" id="bz">ALARM 07:30</div><div class="bic" id="bic" style="color:var(--cr)">{{bell}}</div>
<div class="vb mono">VIBRATE</div></div></div>
<div class="abs bag2"><svg viewBox="0 0 520 300" width="520" height="300"><path d="M66 0 H454 L430 280 H90 Z" fill="#1e293b" stroke="#475569" stroke-width="6"/>
<path d="M120 60 H400" stroke="#334155" stroke-width="6" stroke-dasharray="14 12"/></svg></div>
<svg class="abs" width="1920" height="1080" style="left:0;top:0"><g id="zz" fill="none" stroke="var(--cr)" stroke-width="6" stroke-linecap="round">
<path d="M440 300 q-30 30 0 60 q30 30 0 60"/><path d="M400 280 q-40 50 0 100 q40 50 0 100"/><path d="M760 300 q30 30 0 60 q-30 30 0 60"/><path d="M800 280 q40 50 0 100 q-40 50 0 100"/></g></svg>
<div class="abs info"><div class="kick" style="color:var(--cr)" id="kk">{{kick}}</div>{{rows}}</div>
<div class="abs stamp" id="st"><div class="smini">{{card}}</div>{{title}}</div></div>
<div class="abs flash" id="fl"></div>""", bell=icon("bell", "neon"), kick=_esc(p.get("kicker", "SILENT ≠ SAFE")), rows=rr,
             card='<div class="mc"></div>', title=_esc(p.get("title", "INSTANT RED CARD")))
    css = """
.bag{left:340px;top:290px}.bag2{left:340px;top:520px}
.ph{left:470px;top:150px;width:260px;height:500px;border-radius:40px;background:#0b1220;border:8px solid #334155;box-shadow:0 30px 60px rgba(0,0,0,.6)}
.scr{position:absolute;inset:14px;border-radius:28px;background:linear-gradient(180deg,#1f0a0a,#3b0d0d);overflow:hidden;text-align:center}
.bz{margin-top:40px;font-size:28px;font-weight:700;color:#fecaca}.bic{margin:30px auto 0;width:120px;height:120px}.bic svg{width:120px;height:120px}
.vb{margin-top:30px;font-size:24px;color:#fca5a5;letter-spacing:.3em}
.info{left:1000px;top:250px;width:800px}
.rw{display:flex;align-items:center;gap:22px;font-size:50px;font-weight:800;margin-top:34px;line-height:1.15}
.rx{flex:none;width:70px;height:70px;color:var(--cr)}.rx svg{width:70px;height:70px}
.stamp{left:1000px;top:580px;display:flex;align-items:center;gap:26px;font-size:70px;font-weight:900;color:#fff;background:var(--cr);
  padding:18px 36px;border-radius:18px;box-shadow:0 0 50px var(--crS);transform-origin:20% 50%}
.mc{width:54px;height:76px;border-radius:8px;background:#fff;box-shadow:inset 0 0 0 6px #fecaca}
.flash{inset:0;background:radial-gradient(ellipse at 30% 45%,rgba(239,68,68,.45),rgba(239,68,68,0) 70%);opacity:0}
"""
    js = """
function seek(t){base(t);
  let vib=0; S.bursts.forEach(b=>{if(t>=b&&t<b+0.8)vib=1-(t-b)/0.8});
  if(t>=S.red) vib=Math.max(vib,0.5);
  const jx=vib*Math.sin(t*170)*9, jr=vib*Math.sin(t*130)*2.2, a=P(t,0,0.6,'out');
  tf($('ph'),`translate(${jx}px,${(1-a)*200}px) rotate(${jr}deg)`); op($('ph'),clamp(t*5));
  op($('zz'),vib>0.05?vib:0);
  S.bursts.forEach((b,k)=>{if(k<3)wave($('w'+k),t,b,1.2*3,4)});
  const al=P(t,S.alarm,0.3,'back'); op($('bz'),clamp((t-S.alarm)*5)); tf($('bic'),`scale(${al}) rotate(${Math.sin(t*28)*14*al}deg)`);
  op($('kk'),P(t,0.3,0.5));
  for(let k=0;$('rw'+k);k++){const q=P(t,0.6+k*0.7,0.5,'out');op($('rw'+k),q);tf($('rw'+k),`translateX(${(1-q)*80}px)`)}
  const st=P(t,S.red,0.32,'snap'); op($('st'),t>S.red?1:0); tf($('st'),`scale(${lerp(2.2,1,st)}) rotate(${lerp(-8,-3,st)}deg)`);
  op($('fl'),t>S.red?0.8*Math.max(0,1-(t-S.red)/0.6):0);
}
"""
    cues = [(b, "phone_buzz") for b in bursts] + [(s["alarm"], "alarm"), (red, "card_slam"), (red + 0.1, "reveal")]
    return body, css, js, s, dict(cam=dict(rx=[2, 4], ry=[6, -4], z=[0, 50])), cues


def t_power_off_toggle(p, T, C, A):
    off = _cue(C, "off", 0.22 * T, T, 0.8)
    rows = p.get("rows") or ["Alarm 06:30", "Alarm 07:00", "Timer 08:15", "Reminder: Exam!"]
    al = _cue(C, "alarm", max(off + 1.2, 0.5 * T), T, off + 0.6)
    step = min(0.7, max(0.35, (0.86 * T - al) / max(1, len(rows))))
    s = dict(off=off, rows=[al + k * step for k in range(len(rows))])
    s["done"] = s["rows"][-1] + 0.6
    rr = "".join(H('<div class="ar" id="ar{{k}}"><span class="at">{{t}}</span><span class="ms" id="ms{{k}}"><i class="kn"></i></span>'
                   '<span class="ok" id="ok{{k}}">{{ck}}</span></div>', k=k, t=_esc(x), ck=icon("check")) for k, x in enumerate(rows))
    body = H("""<div class="ly"><div class="abs ph" id="ph"><div class="scr" id="scr"><div class="clk" id="clk">08:45</div><div class="dt mono">EXAM DAY</div>
<div class="nt" id="nt"><b>JLPT</b> starts in 15 min</div></div><div class="pw" id="pw">{{pw}}</div><div class="crt" id="crt"></div></div>
<div class="abs tg" id="tg"><div class="tl mono">POWER</div><div class="sw" id="sw"><div class="kb" id="kb"></div><span class="on mono" id="on">ON</span><span class="of mono" id="of">OFF</span></div></div>
<div class="abs al glass" id="al"><div class="kick">ALARMS &amp; TIMERS</div>{{rows}}</div>
<div class="abs dn" id="dn">{{ck}} {{done}}</div></div>""", pw=icon("power"), rows=rr, ck=icon("check"),
             done=_esc(p.get("done", "SAFE TO WALK IN")))
    css = """
.ph{left:300px;top:130px;width:330px;height:640px;border-radius:46px;background:#0b1220;border:9px solid #334155;box-shadow:0 40px 80px rgba(0,0,0,.6);overflow:hidden}
.scr{position:absolute;inset:14px;border-radius:32px;background:linear-gradient(170deg,#0f3b2c,#0b1729 70%);text-align:center}
.clk{font-size:108px;font-weight:800;margin-top:90px}.dt{font-size:24px;letter-spacing:.3em;color:var(--dim)}
.nt{margin:60px 22px 0;padding:18px;border-radius:18px;background:rgba(255,255,255,.1);font-size:26px;font-weight:600}
.pw{position:absolute;left:50%;top:50%;width:120px;height:120px;margin:-60px 0 0 -60px;color:var(--dim);opacity:0}.pw svg{width:120px;height:120px}
.crt{position:absolute;left:14px;right:14px;top:50%;height:4px;background:#e2e8f0;opacity:0;box-shadow:0 0 30px #fff}
.tg{left:760px;top:170px}.tl{font-size:26px;letter-spacing:.3em;color:var(--dim);margin-bottom:16px}
.sw{position:relative;width:360px;height:150px;border-radius:75px;background:var(--em);box-shadow:0 0 50px var(--emS)}
.kb{position:absolute;top:14px;left:224px;width:122px;height:122px;border-radius:50%;background:#fff;box-shadow:0 10px 30px rgba(0,0,0,.4)}
.on,.of{position:absolute;top:50px;font-size:40px;font-weight:700}.on{left:46px;color:#052e16}.of{right:46px;color:#cbd5e1;opacity:0}
.al{left:1200px;top:150px;width:600px;padding:34px 40px}
.ar{display:flex;align-items:center;gap:22px;margin-top:26px;font-size:36px;font-weight:700}
.at{flex:1}.ms{position:relative;width:96px;height:52px;border-radius:26px;background:var(--em)}
.ms .kn{position:absolute;top:6px;left:50px;width:40px;height:40px;border-radius:50%;background:#fff}
.ok{width:46px;height:46px;color:var(--em);opacity:0}.ok svg{width:46px;height:46px;stroke-width:9}
.dn{left:760px;top:420px;display:flex;align-items:center;gap:20px;font-size:54px;font-weight:900;color:var(--em);text-shadow:0 0 30px var(--emS)}
.dn svg{width:64px;height:64px;stroke-width:9}
"""
    js = """
function seek(t){base(t);
  const a=P(t,0,0.6,'out'); tf($('ph'),`translateY(${(1-a)*120}px) rotateY(${lerp(18,10,a)}deg)`); op($('ph'),clamp(t*5));
  op($('tg'),P(t,0.15,0.5)); const u=P(t,S.off,0.35,'inout');
  tf($('kb'),`translateX(${-210*u}px)`); $('sw').style.background=u>0.5?'#334155':'var(--em)'; $('sw').style.boxShadow=u>0.5?'none':'0 0 50px var(--emS)';
  op($('on'),1-u); op($('of'),u);
  const c=P(t,S.off+0.15,0.35,'in'); op($('scr'),1-c); op($('crt'),t>S.off+0.15&&t<S.off+0.7?Math.sin(Math.PI*clamp((t-S.off-0.15)/0.55)):0);
  tf($('crt'),`scaleX(${1-0.95*P(t,S.off+0.35,0.35)}) scaleY(${1+8*(1-c)})`);
  op($('pw'),P(t,S.off+0.6,0.4)*0.9);
  op($('al'),P(t,S.rows[0]-0.6,0.5)); tf($('al'),`translateX(${(1-P(t,S.rows[0]-0.6,0.6))*80}px)`);
  S.rows.forEach((t0,k)=>{const v=P(t,t0,0.25,'inout');const kn=$('ms'+k);tf(kn.firstChild,`translateX(${-44*v}px)`);
    kn.style.background=v>0.5?'#334155':'var(--em)';const ok=P(t,t0+0.15,0.3,'back');op($('ok'+k),ok);tf($('ok'+k),`scale(${ok})`)});
  const d=P(t,S.done,0.4,'back');op($('dn'),clamp((t-S.done)*5));tf($('dn'),`scale(${lerp(0.6,1,d)})`);
}
"""
    cues = [(off, "power_down")] + [(x, "mouse_click") for x in s["rows"]] + [(s["done"], "check")]
    return body, css, js, s, dict(cam=dict(rx=[3, 1], ry=[-6, 4], z=[0, 40])), cues


def t_watch_compare(p, T, C, A):
    ok = _cue(C, "ok", 0.15 * T, T, 0.6)
    ban = _cue(C, "ban", 0.55 * T, T, ok + 0.8)
    L, R = p.get("left") or {}, p.get("right") or {}
    s = dict(ok=ok, ban=ban, beep=max(0.4, ban - 0.7))
    body = H("""<div class="ly"><div class="abs pn pl glass" id="pl"><div class="kick" style="color:var(--cr)">{{lt}}</div>
<div class="sw" id="sww"><div class="sface"><div class="sd" id="sd">12:04</div><div class="sn mono">BEEP · NOTIFY</div></div>
<svg class="abs bp" id="bp" viewBox="0 0 400 300"><g fill="none" stroke="var(--cr)" stroke-width="6" stroke-linecap="round">
<path d="M40 110 q-24 40 0 80"/><path d="M10 90 q-34 60 0 120"/><path d="M360 110 q24 40 0 80"/><path d="M390 90 q34 60 0 120"/></g></svg>
<svg class="abs xx" viewBox="0 0 300 300"><path id="x1" data-draw d="M30 30 L270 270"/><path id="x2" data-draw d="M270 30 L30 270"/></svg></div>
<div class="stp" id="stp">{{lg}}</div></div>
<div class="abs pn pr glass" id="pr"><div class="kick">{{rt}}</div>
<div class="an"><svg viewBox="0 0 300 300" width="300" height="300"><circle cx="150" cy="150" r="132" fill="#0b1220" stroke="#cbd5e1" stroke-width="10"/>
{{ticks}}<line id="hh" x1="150" y1="150" x2="150" y2="86" stroke="#f1f5f9" stroke-width="10" stroke-linecap="round"/>
<line id="mh" x1="150" y1="150" x2="150" y2="52" stroke="#f1f5f9" stroke-width="7" stroke-linecap="round"/>
<line id="sh" x1="150" y1="170" x2="150" y2="34" stroke="var(--em)" stroke-width="4" stroke-linecap="round"/><circle cx="150" cy="150" r="9" fill="var(--em)"/></svg></div>
<div class="okb" id="okb">{{ck}} {{rg}}</div></div></div>""", lt=_esc(L.get("title", "SMARTWATCH · DIGITAL BEEP")),
             rt=_esc(R.get("title", "SILENT ANALOG WATCH")), lg=_esc(L.get("tag", "BANNED")), rg=_esc(R.get("tag", "ALLOWED")),
             ck=icon("check"),
             ticks="".join('<line x1="150" y1="28" x2="150" y2="%d" stroke="#94a3b8" stroke-width="%d" transform="rotate(%d 150 150)"/>'
                           % (44 if k % 3 == 0 else 38, 6 if k % 3 == 0 else 3, k * 30) for k in range(12)))
    css = """
.pn{top:140px;width:760px;height:640px;padding:40px;text-align:center}.pl{left:150px}.pr{left:1010px}
.sw{position:relative;width:300px;height:340px;margin:50px auto 0}
.sface{position:absolute;left:30px;top:30px;width:240px;height:280px;border-radius:56px;background:#020617;border:10px solid #475569;
  display:flex;flex-direction:column;align-items:center;justify-content:center}
.sd{font-size:76px;font-weight:800;color:#e2e8f0}.sn{font-size:20px;color:var(--cr);letter-spacing:.16em;margin-top:8px}
.bp{left:-50px;top:20px;width:400px;height:300px;opacity:0}
.xx{left:0;top:20px;width:300px;height:300px;fill:none;stroke:var(--cr);stroke-width:18;stroke-linecap:round;filter:drop-shadow(0 0 14px rgba(239,68,68,.7))}
.stp{display:inline-block;margin-top:40px;font-size:60px;font-weight:900;letter-spacing:.16em;color:var(--cr);border:7px solid var(--cr);padding:6px 30px;
  border-radius:14px;opacity:0}
.an{width:300px;height:300px;margin:70px auto 0}
.okb{display:inline-flex;align-items:center;gap:16px;margin-top:40px;font-size:54px;font-weight:900;color:var(--em);letter-spacing:.1em;opacity:0}
.okb svg{width:62px;height:62px;stroke-width:10}
"""
    js = """
function seek(t){base(t);
  op($('pl'),P(t,0,0.5)); op($('pr'),P(t,0.15,0.5)); tf($('pl'),`translateX(${(1-P(t,0,0.6))*-80}px) rotateY(8deg)`);
  tf($('pr'),`translateX(${(1-P(t,0.15,0.6))*80}px) rotateY(-8deg)`);
  const sec=Math.floor(t)+P(t%1,0,0.12,'back'); $('sh').setAttribute('transform',`rotate(${(12+sec)*6} 150 150)`);
  $('mh').setAttribute('transform',`rotate(${48+t*0.1} 150 150)`); $('hh').setAttribute('transform',`rotate(${310+t*0.008} 150 150)`);
  const ok=P(t,S.ok,0.4,'back'); op($('okb'),clamp((t-S.ok)*5)); tf($('okb'),`scale(${lerp(0.5,1,ok)})`);
  const bp=t>S.beep&&t<S.ban+0.3?(Math.floor((t-S.beep)*6)%2?0.2:1):0; op($('bp'),bp);
  const [sx,sy]=shk(t,S.beep,6,S.ban-S.beep); tf($('sww'),`translate(${sx}px,${sy}px)`);
  draw($('x1'),P(t,S.ban,0.25,'snap')); draw($('x2'),P(t,S.ban+0.12,0.25,'snap'));
  const st=P(t,S.ban+0.3,0.3,'snap'); op($('stp'),t>S.ban+0.3?1:0); tf($('stp'),`scale(${lerp(2.4,1,st)}) rotate(-6deg)`);
  op($('pl'),P(t,0,0.5)*(t>S.ban?1:0.92));
}
"""
    cues = [(ok, "check"), (s["beep"], "beep"), (ban, "stamp"), (ban + 0.3, "card_slam")] + [(ok + k, "tick") for k in range(1, 3)]
    return body, css, js, s, dict(cam=dict(rx=[4, 2], ry=[0, 0], z=[0, 50], sway=0.6)), cues


def t_exam_desk(p, T, C, A):
    allowed = p.get("allowed") or [{"label": "Test voucher", "icon": "voucher"}, {"label": "Photo ID", "icon": "id"},
                                   {"label": "2 × HB / 2B pencils", "icon": "pencil"}, {"label": "Clean eraser", "icon": "eraser"}]
    banned = p.get("banned") or [{"label": "Pen", "icon": "pen"}, {"label": "Correction tape", "icon": "tape"}]
    ban = _cue(C, "ban", 0.62 * T, T, 1.5)
    step = min(0.7, max(0.3, (ban - 0.6) / max(1, len(allowed))))
    s = dict(items=[0.4 + k * step for k in range(len(allowed))], ban=ban, bans=[ban + k * 0.8 for k in range(len(banned))])
    s["done"] = s["bans"][-1] + 0.9 if banned else ban
    pos = [(230, 120), (620, 120), (1010, 120), (1400, 120), (1400, 400)]
    it = "".join(H('<div class="it" id="it{{k}}" style="left:{{x}}px;top:{{y}}px"><div class="ib">{{ic}}</div><div class="il">{{l}}</div>'
                   '<div class="iok">{{ck}}</div></div>', k=k, x=pos[k % 5][0], y=pos[k % 5][1] + 280 * (k // 5), ic=icon(a.get("icon", "star")),
                   l=_esc(a.get("label", "")), ck=icon("check")) for k, a in enumerate(allowed))
    bn = "".join(H('<div class="bn" id="bn{{k}}" style="left:{{x}}px"><div class="ib">{{ic}}</div><div class="il">{{l}}</div>'
                   '<svg class="abs bx" viewBox="0 0 200 200"><path id="bx{{k}}a" data-draw d="M20 20 L180 180"/><path id="bx{{k}}b" data-draw d="M180 20 L20 180"/></svg></div>',
                   k=k, x=520 + k * 520, ic=icon(b.get("icon", "pen")), l=_esc("NO " + b.get("label", "").upper())) for k, b in enumerate(banned))
    body = H("""<div class="ly"><div class="abs desk" id="desk"><div class="wood"></div>{{it}}<div class="bans">{{bn}}</div></div>
<div class="abs dn" id="dn">{{ck}} {{done}}</div></div>""", it=it, bn=bn, ck=icon("check"), done=_esc(p.get("done", "JUST CLEAN, SIMPLE TOOLS")))
    css = """
.desk{left:110px;top:120px;width:1700px;height:690px;transform-origin:50% 30%;transform:rotateX(34deg);border-radius:30px;
  background:linear-gradient(160deg,#1e293b,#0f172a);border:2px solid rgba(148,163,184,.25);box-shadow:0 60px 120px rgba(0,0,0,.6)}
.wood{position:absolute;inset:0;border-radius:30px;background-image:linear-gradient(rgba(148,163,184,.06) 2px,transparent 2px),
  linear-gradient(90deg,rgba(148,163,184,.06) 2px,transparent 2px);background-size:60px 60px}
.it{position:absolute;width:230px;text-align:center}
.ib{width:170px;height:170px;margin:0 auto;color:#e2e8f0}.ib svg{width:170px;height:170px;stroke-width:4.5}
.il{font-size:30px;font-weight:800;margin-top:12px}
.iok{position:absolute;right:16px;top:-6px;width:56px;height:56px;border-radius:50%;background:var(--em);color:#04210f;padding:9px;opacity:0;
  box-shadow:0 0 24px var(--emS)}.iok svg{width:38px;height:38px;stroke-width:12}
.bans{position:absolute;left:0;right:0;top:380px}
.bn{position:absolute;width:300px;text-align:center;opacity:0}
.bn .ib{color:#fca5a5}.bn .il{color:var(--cr)}
.bx{left:50px;top:-15px;width:200px;height:200px;fill:none;stroke:var(--cr);stroke-width:14;stroke-linecap:round}
.dn{left:0;right:0;top:770px;display:flex;justify-content:center;align-items:center;gap:18px;font-size:52px;font-weight:900;color:var(--em);
  text-shadow:0 0 30px var(--emS);opacity:0}.dn svg{width:60px;height:60px;stroke-width:10}
"""
    js = """
function setup(){S.items.forEach((t0,k)=>{const e=$('it'+k);e.querySelectorAll('.ib path,.ib rect,.ib circle,.ib line').forEach(dash)})}
function seek(t){base(t);
  const a=P(t,0,0.7,'out'); tf($('desk'),`rotateX(${lerp(48,34,a)}deg) translateY(${(1-a)*60}px)`); op($('desk'),clamp(t*5));
  S.items.forEach((t0,k)=>{const e=$('it'+k);const u=P(t,t0,0.6,'soft');op(e,clamp((t-t0)*6));
    e.querySelectorAll('.ib path,.ib rect,.ib circle,.ib line').forEach(q=>draw(q,u));
    const ok=P(t,t0+0.45,0.3,'back');op(e.querySelector('.iok'),clamp((t-t0-0.45)*6));tf(e.querySelector('.iok'),`scale(${ok})`)});
  S.bans.forEach((t0,k)=>{const e=$('bn'+k);const u=P(t,t0-0.35,0.45,'out');op(e,u);tf(e,`translateX(${(1-u)*400}px)`);
    draw($('bx'+k+'a'),P(t,t0,0.22,'snap'));draw($('bx'+k+'b'),P(t,t0+0.1,0.22,'snap'));
    const [sx,sy]=shk(t,t0,8,0.3); e.style.marginLeft=sx+'px'});
  op($('dn'),P(t,S.done,0.4)); tf($('dn'),`translateY(${(1-P(t,S.done,0.5,'back'))*30}px)`);
}
"""
    cues = [(x + 0.45, "pin") for x in s["items"]] + [(x - 0.35, "slide") for x in s["bans"]] + [(x, "stamp") for x in s["bans"]] + \
           [(s["done"], "check")]
    return body, css, js, s, dict(cam=dict(rx=[2, -2], ry=[-3, 3], z=[0, 60])), cues


PASSAGE = ["日本で働く外国人は、年々増えている。", "多くの人は、言葉の壁が一番の問題だと考える。", "しかし、実際に困っているのは、",
           "職場のルールや習慣の違いだという。", "例えば、時間の守り方や報告の仕方である。", "つまり、言葉だけでは十分ではない。"]
QUESTION = "問1　筆者が一番言いたいことは何か。"


def t_dokkai_scanner(p, T, C, A):
    mode = p.get("mode", "panic")
    lines = p.get("passage") or PASSAGE
    q = p.get("question") or QUESTION
    opts = p.get("options") or ["1　言葉の壁", "2　職場の習慣", "3　給料", "4　天気"]
    if mode == "panic":
        st = _cue(C, "stop", 0.86 * T, T, 2.0)
        s = dict(mode=mode, stop=st, read0=0.4, read1=min(st - 1.6, 0.62 * T), guess=min(st - 1.2, 0.7 * T))
        s["read1"] = max(s["read0"] + 1.0, s["read1"])
    else:
        cl = _cue(C, "clue", 0.62 * T, T, 1.6)
        s = dict(mode=mode, jump=0.35, hunt=min(cl - 1.0, max(1.6, 0.32 * T)), clue=cl, stop=99)
    kanji = [(1, 3), (2, 5), (3, 2)]                             # (line, char) of "hard kanji" boxes
    ln = "".join('<div class="pl jp" id="pl%d">%s</div>' % (k, _esc(x)) for k, x in enumerate(lines))
    op_ = "".join('<div class="op jp" id="op%d"><span class="oq mono" id="oq%d">?</span>%s</div>' % (k, k, _esc(x)) for k, x in enumerate(opts))
    body = H("""<div class="ly"><div class="abs sheet" id="sh"><div class="sh-h mono">JLPT 読解 · READING SECTION</div>
<div class="psg" id="psg">{{ln}}<div class="crawl" id="cr"></div></div>
<div class="qb" id="qb"><div class="qt jp">{{q}}</div><div class="ops">{{opts}}</div><div class="lock" id="lk"><i></i><i></i><i></i><i></i></div></div>
<div class="beam" id="bm"></div><div class="mag" id="mg">{{mag}}</div><div class="clue" id="cl"></div></div>
<div class="abs side" id="sd"><div class="kick" id="kk" style="color:{{kc}}">{{kick}}</div><div class="tm mono" id="tm">10:00</div>
<div class="tags" id="tg"></div></div><div class="abs stop" id="sp">STOP</div></div>""", ln=ln, q=_esc(q), opts=op_, mag=icon("search"),
             kc="var(--cr)" if mode == "panic" else "var(--em)",
             kick=_esc(p.get("kicker", "READING EVERY WORD…" if mode == "panic" else "① QUESTION FIRST")))
    css = """
.sheet{left:160px;top:110px;width:1060px;height:740px;border-radius:18px;background:linear-gradient(170deg,#e9eef6,#d5dce8);color:#0f172a;
  padding:34px 46px;box-shadow:0 50px 100px rgba(0,0,0,.6);transform-origin:50% 50%}
.sh-h{font-size:20px;letter-spacing:.2em;color:#475569;border-bottom:2px solid #94a3b8;padding-bottom:10px}
.psg{position:relative;margin-top:18px}
.pl{font-size:34px;font-weight:700;line-height:1.75;white-space:nowrap;position:relative}
.crawl{position:absolute;left:-8px;height:58px;width:0;background:rgba(239,68,68,.22);border-radius:6px}
.qb{position:relative;margin-top:22px;border:3px solid #0f172a;border-radius:12px;padding:18px 24px}
.qt{font-size:32px;font-weight:900}.ops{display:grid;grid-template-columns:1fr 1fr;gap:8px 30px;margin-top:12px}
.op{font-size:28px;font-weight:700;display:flex;gap:12px;align-items:center}
.oq{width:34px;height:34px;border-radius:50%;background:var(--cr);color:#fff;font-size:22px;display:inline-flex;align-items:center;justify-content:center;opacity:0}
.lock{position:absolute;inset:-16px;pointer-events:none;opacity:0}
.lock i{position:absolute;width:42px;height:42px;border:6px solid var(--em)}
.lock i:nth-child(1){left:0;top:0;border-right:none;border-bottom:none}.lock i:nth-child(2){right:0;top:0;border-left:none;border-bottom:none}
.lock i:nth-child(3){left:0;bottom:0;border-right:none;border-top:none}.lock i:nth-child(4){right:0;bottom:0;border-left:none;border-top:none}
.beam{position:absolute;left:-30px;right:-30px;height:10px;top:0;background:var(--em);box-shadow:0 0 30px var(--em),0 0 80px var(--em);opacity:0;border-radius:5px}
.mag{position:absolute;width:150px;height:150px;color:#0f766e;opacity:0;left:0;top:0}.mag svg{width:150px;height:150px;stroke-width:7}
.clue{position:absolute;border:5px solid var(--em);border-radius:10px;box-shadow:0 0 30px var(--emS);opacity:0}
.side{left:1290px;top:160px;width:520px}
.tm{font-size:120px;font-weight:700;margin-top:16px;letter-spacing:.02em}
.tags{margin-top:30px;display:flex;flex-direction:column;gap:18px}
.tg2{font-size:38px;font-weight:800;display:flex;gap:14px;align-items:center}
.stop{left:300px;top:330px;font-size:240px;font-weight:900;color:var(--cr);border:16px solid var(--cr);border-radius:30px;padding:0 50px;
  letter-spacing:.06em;opacity:0;background:rgba(7,11,20,.55);box-shadow:0 0 80px var(--crS)}
"""
    js = """
let LN=[],QB=null,CL=null;
function setup(){LN=[...document.querySelectorAll('.pl')].map(e=>({e,y:e.offsetTop,h:e.offsetHeight,w:e.scrollWidth}));
  const q=$('qb');QB={y:q.offsetTop,h:q.offsetHeight};const l=LN[Math.min(3,LN.length-1)];CL={x:-10,y:l.y+$('psg').offsetTop,w:l.w+20,h:l.h};
  const tg=$('tg');tg.innerHTML=D.tags.map((x,k)=>`<div class="tg2" id="tg${k}" style="color:${x[1]}">${x[0]}</div>`).join('')}
function seek(t){base(t);
  const a=P(t,0,0.7,'out'); tf($('sh'),`rotateX(${lerp(26,16,a)}deg) rotateY(${lerp(-22,-12,a)}deg) rotateZ(-1.5deg) translateY(${(1-a)*80}px)`);
  op($('sh'),clamp(t*5)); op($('kk'),P(t,0.2,0.5));
  const off=$('psg').offsetTop;
  if(S.mode==='panic'){
    const u=P(t,S.read0,S.read1-S.read0,'lin'); const n=LN.length; const pos=u*n; const k=Math.min(n-1,Math.floor(pos));
    const cr=$('cr'); cr.style.top=(LN[k].y)+'px'; cr.style.width=((pos-k)*LN[k].w+16)+'px'; op(cr,t>S.read0&&t<S.read1+0.2?1:0);
    LN.forEach((l,i)=>{l.e.style.color=i<k?'#64748b':'#0f172a'});
    const left=Math.max(0,600*(1-P(t,0.2,S.guess,'in'))); $('tm').textContent=pad(left/60)+':'+pad(left%60);
    $('tm').style.color=left<120?'var(--cr)':'var(--tx)';
    for(let i=0;$('oq'+i);i++){const g=P(t,S.guess+i*0.18,0.25,'back');op($('oq'+i),clamp((t-S.guess-i*0.18)*6));tf($('oq'+i),`scale(${g})`)}
    D.tags.forEach((x,k)=>op($('tg'+k),P(t,S.read0+0.8+k*(S.read1-S.read0)/3,0.4)));
    const st=P(t,S.stop,0.3,'snap'); op($('sp'),t>S.stop?1:0); tf($('sp'),`scale(${lerp(2.2,1,st)}) rotate(-8deg)`);
    if(t>S.stop) op($('sh'),0.45);
  } else {
    const bm=$('bm'); const yq=QB.y+QB.h/2, yh=lerp(off,off+LN[LN.length-1].y,0.5+0.5*Math.sin(t*2.2));
    const j=P(t,S.jump,0.35,'snap'); let y=lerp(off-30,yq,j); const h=P(t,S.hunt,0.6,'inout'); y=lerp(y,yh,h);
    const c=P(t,S.clue-0.5,0.5,'inout'); y=lerp(y,CL.y+CL.h/2,c);
    bm.style.top=y+'px'; op(bm,t>S.jump&&t<S.clue+0.6?0.85:0);
    const lk=P(t,S.jump+0.35,0.3,'back'); op($('lk'),clamp((t-S.jump-0.3)*5)*(1-0.7*h)); tf($('lk'),`scale(${lerp(1.3,1,lk)})`);
    const mg=$('mg'); op(mg,h*(1-P(t,S.clue,0.3))); tf(mg,`translate(${300+260*Math.sin(t*1.7)}px,${y-90}px)`);
    const cl=$('cl'); Object.assign(cl.style,{left:CL.x+'px',top:CL.y+'px',width:CL.w+'px',height:CL.h+'px'});
    op(cl,P(t,S.clue,0.3)); tf(cl,`scale(${lerp(1.25,1,P(t,S.clue,0.35,'back'))})`);
    $('tm').textContent=t<S.hunt?'Q → FIRST':'HUNTING'; $('tm').style.fontSize='72px'; $('tm').style.color='var(--em)';
    D.tags.forEach((x,k)=>op($('tg'+k),P(t,[S.jump+0.5,S.hunt+0.2,S.clue+0.2][k]||0,0.4)));
  }
}
"""
    tags = [["✕ Reads every word", "var(--cr)"], ["✕ Panics at hard kanji", "var(--cr)"], ["✕ Guesses the last 5", "var(--cr)"]] \
        if mode == "panic" else [["① Read the question", "var(--em)"], ["② Hunt the clue", "var(--em)"], ["✓ CLUE FOUND", "var(--yl)"]]
    if mode == "panic":
        cues = [(s["read0"] + k * 0.9, "clock_tick") for k in range(int((s["read1"] - s["read0"]) / 0.9))] + \
               [(s["guess"], "buzzer"), (s["stop"], "card_slam")]
    else:
        cues = [(s["jump"], "whoosh"), (s["jump"] + 0.35, "radar_ping"), (s["hunt"], "whoosh_s"), (s["clue"], "reveal")]
    return body, css, js, s, dict(tags=tags, kanji=kanji, cam=dict(rx=[2, 0], ry=[4, -4], z=[0, 50])), cues


def _passage_rows(rows):
    return "".join(H('<div class="pr" id="pr{{k}}"><div class="pj jp">{{jp}}</div><div class="pe">{{en}}</div><div class="pt mono" id="pt{{k}}"></div></div>',
                     k=k, jp=r.get("jp", ""), en=_esc(r.get("en", ""))) for k, r in enumerate(rows))


PROWS_CSS = """
.pp{left:240px;top:352px;width:1440px;padding:26px 46px 22px}
.pr{position:relative;padding:12px 20px 10px;border-radius:14px;margin:16px 0 4px;border:2px solid transparent}
.pj{font-size:42px;font-weight:900;line-height:1.3}.pe{font-size:26px;font-weight:600;color:var(--dim);margin-top:2px}
.pt{position:absolute;right:24px;top:-22px;font-size:22px;font-weight:700;letter-spacing:.14em;padding:5px 14px;border-radius:8px;opacity:0;background:#0b1220}
.hlw{position:relative;display:inline-block}
.hlw .mk{position:absolute;left:-8px;right:-8px;top:12%;height:82%;background:var(--cr);border-radius:8px;transform-origin:0 50%;transform:scaleX(0);z-index:-1;
  box-shadow:0 0 30px var(--crS)}
"""


def t_dokkai_shikashi_highlight(p, T, C, A):
    sw = _cue(C, "swipe", 0.3 * T, T, 2.0)
    tr = _cue(C, "trap", max(sw + 1.2, 0.55 * T), T, sw + 0.8)
    tu = _cue(C, "true", max(tr + 1.2, 0.76 * T), T, tr + 0.8)
    s = dict(swipe=sw, trap=tr, true=tu, card=sw - 0.9)
    bf = p.get("before") or {"jp": "日本語は難しいと言う人が多い。", "en": "Many people say Japanese is difficult."}
    af = p.get("after") or {"jp": "毎日続ければ、だれでも上手になれる。", "en": "If you keep going every day, anyone can get good at it."}
    rows = [dict(bf), {"jp": '<span class="hlw"><span class="mk" id="mk"></span>しかし</span>、', "en": "HOWEVER / BUT"}, dict(af)]
    rows[0]["jp"], rows[2]["jp"] = _esc(rows[0]["jp"]), _esc(rows[2]["jp"])
    body = ('<div class="ly">' + word_card("wc", "しかし", "SHIKASHI", p.get("meaning", "HOWEVER / BUT"), "var(--cr)") +
            '<div class="abs pp glass" id="pp"><div class="kick" style="color:var(--dim)">JLPT PASSAGE · SIGNAL WORD SCAN</div>' +
            _passage_rows(rows) + '</div></div>')
    css = WCARD_CSS + PROWS_CSS
    js = WCARD_JS + """
function setup(){$('pt0').textContent='BEFORE = TRAP';$('pt0').style.cssText+=';color:#fff;background:var(--cr)';
  $('pt2').textContent="AFTER = AUTHOR'S TRUE OPINION ✓";$('pt2').style.cssText+=';color:#04210f;background:var(--em)';
  $('pt1').textContent='SIGNAL WORD';$('pt1').style.cssText+=';color:var(--cr);border:2px solid var(--cr)'}
function seek(t){base(t);
  wcard(t,'wc',S.card,[-540,-150,0.42]);
  const a=P(t,S.card,0.7,'out'); op($('pp'),a); tf($('pp'),`translateY(${(1-a)*120}px) rotateX(${(1-a)*18+3}deg)`);
  for(let k=0;k<3;k++){const q=P(t,S.card+0.15+k*0.18,0.5);op($('pr'+k),q)}
  const m=P(t,S.swipe,0.55,'inout'); tf($('mk'),`scaleX(${m})`); op($('pt1'),P(t,S.swipe+0.4,0.4));
  const tr=P(t,S.trap,0.5); const r0=$('pr0'); r0.style.opacity=lerp(1,0.32,tr); r0.style.filter=tr>0.02?`blur(${1.6*tr}px)`:'none';
  r0.style.borderColor=`rgba(239,68,68,${0.8*tr})`; op($('pt0'),tr); tf(r0,`translateX(${-20*tr}px)`);
  const tu=P(t,S.true,0.5); const r2=$('pr2'); r2.style.borderColor=`rgba(0,230,118,${tu})`;
  r2.style.boxShadow=tu>0.01?`0 0 ${40*tu}px rgba(0,230,118,${0.35*tu}),inset 0 0 ${30*tu}px rgba(0,230,118,${0.15*tu})`:'none';
  r2.querySelector('.pj').style.color=tu>0.5?'var(--em)':'var(--tx)'; op($('pt2'),tu); tf(r2,`scale(${1+0.03*P(t,S.true,0.4,'back')})`);
}
"""
    cues = [(0.05, "whoosh"), (sw, "marker"), (tr, "stamp"), (tu, "reveal")]
    return body, css, js, s, dict(cam=dict(rx=[3, 1], ry=[-3, 3], z=[0, 40])), cues


def t_dokkai_tsumari_funnel(p, T, C, A):
    co = _cue(C, "collapse", 0.42 * T, T, 1.8)
    s = dict(card=co - 1.0, collapse=co, out=co + 0.9)
    lines = p.get("lines") or ["外国人が日本で働くとき、言葉も大切だが、", "職場の習慣を知ることも同じくらい大切だ。", "時間の守り方、報告の仕方、", "あいさつの仕方などである。",
                               "これらを知らないと、誤解が生まれる。"]
    sm = p.get("summary") or {"jp": "つまり、習慣を知ることが大切だ。", "en": "= MAIN ANSWER: knowing the work culture matters"}
    ln = "".join('<div class="dl jp" id="dl%d">%s</div>' % (k, _esc(x)) for k, x in enumerate(lines))
    body = ('<div class="ly">' + word_card("wc", "つまり", "TSUMARI", p.get("meaning", "IN OTHER WORDS"), "var(--gd)") +
            H("""<div class="abs dense glass" id="dn"><div class="kick" style="color:var(--dim)">DENSE PASSAGE</div>{{ln}}</div>
<svg class="abs fun" id="fn" viewBox="0 0 420 520"><path id="f1" data-draw d="M10 20 L300 200 L300 320 L10 500"/><path id="f2" data-draw d="M10 20 H40 M10 500 H40"/>
<path id="f3" data-draw d="M300 200 H410 M300 320 H410"/></svg>
<div class="abs sum" id="sm"><div class="sj jp">{{sj}}</div><div class="se">{{se}}</div></div></div>""", ln=ln, sj=_esc(sm.get("jp", "")),
              se=_esc(sm.get("en", ""))))
    css = WCARD_CSS + """
.dense{left:110px;top:330px;width:760px;padding:26px 36px}
.dl{font-size:31px;font-weight:700;line-height:1.7;color:#cbd5e1;white-space:nowrap}
.fun{left:880px;top:270px;width:420px;height:520px;fill:none;stroke:var(--gd);stroke-width:7;stroke-linecap:round;filter:drop-shadow(0 0 12px rgba(245,158,11,.6))}
.sum{left:1300px;top:420px;width:560px;padding:30px 34px;border-radius:22px;border:3px solid var(--gd);background:rgba(245,158,11,.10);
  box-shadow:0 0 50px rgba(245,158,11,.35)}
.sj{font-size:44px;font-weight:900;color:#fde68a;line-height:1.3}.se{font-size:28px;font-weight:700;color:var(--tx);margin-top:12px}
"""
    js = WCARD_JS + """
function seek(t){base(t);
  wcard(t,'wc',S.card,[-560,-170,0.38]);
  const a=P(t,S.card,0.6); op($('dn'),a); tf($('dn'),`translateX(${(1-a)*-80}px) rotateY(10deg)`);
  ['f1','f2','f3'].forEach((k,i)=>draw($(k),P(t,S.card+0.3+i*0.1,0.6,'inout')));
  for(let k=0;$('dl'+k);k++){const e=$('dl'+k);const u=P(t,S.collapse+k*0.07,0.7,'in');
    tf(e,`translate(${u*820}px,${u*(240-(70+k*53))}px) scale(${1-0.85*u})`); op(e,1-u*0.95); e.style.color=u>0.3?'var(--gd)':'#cbd5e1'}
  const o=P(t,S.out,0.5,'back'); op($('sm'),clamp((t-S.out)*5)); tf($('sm'),`scale(${lerp(0.6,1,o)})`);
}
"""
    cues = [(0.05, "whoosh"), (co, "whoosh"), (s["out"], "reveal")]
    return body, css, js, s, dict(cam=dict(rx=[2, 2], ry=[4, -4], z=[0, 40])), cues


def t_dokkai_wakedewanai_flip(p, T, C, A):
    fl = _cue(C, "flip", 0.6 * T, T, 2.2)
    s = dict(card=min(fl - 1.6, max(1.4, 0.3 * T)), flip=fl)
    st = p.get("statement") or {"jp": "高い物は良い", "en": "Expensive = good"}
    ng = p.get("negated") or {"jp": "高い物が良いわけではない", "en": "Expensive ≠ always good · the author DISAGREES"}
    body = ('<div class="ly">' + word_card("wc", "わけではない", "WAKE DE WA NAI", p.get("meaning", "IT DOES NOT NECESSARILY MEAN"), "var(--em)") +
            H("""<div class="abs fw" id="fw"><div class="fc" id="fc"><div class="ff fg"><div class="fj jp">{{sj}}</div><div class="fe">{{se}}</div><div class="fi">{{ck}}</div></div>
<div class="ff fb"><div class="fj jp">{{nj}}</div><div class="fe">{{ne}}</div><div class="fi">{{cx}}</div></div></div></div>
<div class="abs neq" id="nq">≠</div><div class="abs bar1" id="b1"></div><div class="abs bar2" id="b2"></div></div>""",
              sj=_esc(st.get("jp")), se=_esc(st.get("en")), nj=_esc(ng.get("jp")), ne=_esc(ng.get("en")), ck=icon("check"), cx=icon("cross")))
    css = WCARD_CSS + """
.fw{left:360px;top:400px;width:1200px;height:330px;perspective:1600px}
.fc{position:absolute;inset:0;transform-style:preserve-3d}
.ff{position:absolute;inset:0;border-radius:28px;backface-visibility:hidden;display:flex;flex-direction:column;justify-content:center;padding:0 70px}
.fg{background:linear-gradient(160deg,rgba(0,230,118,.22),rgba(0,230,118,.06));border:3px solid var(--em);box-shadow:0 0 60px var(--emS)}
.fb{background:linear-gradient(160deg,rgba(239,68,68,.28),rgba(127,29,29,.35));border:3px solid var(--cr);box-shadow:0 0 60px var(--crS);transform:rotateX(180deg)}
.fj{font-size:74px;font-weight:900;line-height:1.2}.fe{font-size:36px;font-weight:700;color:#e2e8f0;margin-top:12px}
.fi{position:absolute;right:56px;top:50%;width:110px;height:110px;margin-top:-55px}.fi svg{width:110px;height:110px;stroke-width:10}
.fg .fi{color:var(--em)}.fb .fi{color:var(--cr)}
.neq{left:880px;top:180px;font-size:260px;font-weight:900;color:var(--cr);text-shadow:0 0 60px var(--cr);opacity:0;line-height:1}
.bar1,.bar2{left:330px;width:1260px;height:8px;background:var(--cr);box-shadow:0 0 30px var(--cr);opacity:0;border-radius:4px}
.bar1{top:378px}.bar2{top:752px}
"""
    js = WCARD_JS + """
function seek(t){base(t);
  wcard(t,'wc',S.card,[0,-125,0.55]);
  const a=P(t,S.card,0.6,'out'); op($('fw'),a); tf($('fw'),`translateY(${(1-a)*100}px)`);
  const f=P(t,S.flip,0.5,'back'); tf($('fc'),`rotateX(${180*f}deg) translateZ(${60*Math.sin(Math.PI*clamp((t-S.flip)/0.5))}px)`);
  const n=P(t,S.flip+0.3,0.35,'snap'); op($('nq'),clamp((t-S.flip-0.3)*6)); tf($('nq'),`scale(${lerp(2.2,1,n)})`);
  const b=P(t,S.flip+0.35,0.4,'out'); op($('b1'),b); op($('b2'),b); tf($('b1'),`scaleX(${b})`); tf($('b2'),`scaleX(${b})`);
  const [sx,sy]=shk(t,S.flip+0.3,12,0.35); tf($('fw'),`translate(${sx}px,${sy+(1-a)*100}px)`);
}
"""
    cues = [(0.05, "whoosh"), (fl, "whoosh"), (fl + 0.3, "card_slam"), (fl + 0.35, "hit")]
    return body, css, js, s, dict(cam=dict(rx=[3, 1], ry=[-3, 3], z=[0, 40])), cues


QUIZ_ROWS = [{"jp": "東京に住むのはとても便利だと考える人が多い。", "en": "Many people think living in Tokyo is very convenient."},
             {"jp": "しかし、家賃が高いため、若い人たちは近くの町へ引っ越している。",
              "en": "Shikashi, because the rent is so high, young workers are moving to nearby cities."}]


def t_quiz_hud(p, T, C, A):
    stage = p.get("stage", "passage")
    rows = p.get("sentences") or QUIZ_ROWS
    sk = _cue(C, "shikashi", 0.5 * T, T, 1.0)
    s = dict(stage=stage, shikashi=sk, type0=0.4, type1=max(1.2, sk - 0.4), lock=0.6, ans=1.1)
    jr = []
    for k, r in enumerate(rows):
        jp = _esc(r.get("jp", ""))
        if "しかし" in jp:
            jp = jp.replace("しかし", '<span class="sk" id="sk">しかし</span>', 1)
        jr.append(H('<div class="qr" id="qr{{k}}"><div class="qj jp" id="qj{{k}}">{{jp}}</div><div class="qe" id="qe{{k}}">{{en}}</div></div>', k=k, jp=jp,
                    en=_esc(r.get("en", ""))))
    body = H("""<div class="ly"><div class="abs hud glass" id="hd"><div class="hh"><span class="kick">{{kick}}</span><span class="mono hs" id="hs">{{st}}</span></div>
{{rows}}<div class="lk" id="lk"><i></i><i></i><i></i><i></i></div></div>
<div class="abs ans" id="an">{{ck}} {{ans}}</div></div>""", kick=_esc(p.get("kicker", "QUIZ // 5 SECONDS")), rows="".join(jr), ck=icon("check"),
             st="PASSAGE" if stage == "passage" else "ANSWER LOCK", ans=_esc(p.get("answer", "B · High rent is pushing young workers out")))
    css = """
.hud{left:150px;top:120px;width:1620px;padding:36px 50px 40px}
.hh{display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid rgba(148,163,184,.25);padding-bottom:16px;margin-bottom:12px}
.hs{font-size:24px;letter-spacing:.2em;color:var(--yl)}
.qr{position:relative;padding:16px 18px;border-radius:14px;margin-top:8px}
.qj{font-size:52px;font-weight:900;line-height:1.35}.qe{font-size:32px;font-weight:600;color:var(--dim);margin-top:6px}
.sk{display:inline-block;padding:0 8px;border-radius:8px;border:3px solid transparent}
.lk{position:absolute;pointer-events:none;opacity:0}
.lk i{position:absolute;width:46px;height:46px;border:7px solid var(--em)}
.lk i:nth-child(1){left:0;top:0;border-right:none;border-bottom:none}.lk i:nth-child(2){right:0;top:0;border-left:none;border-bottom:none}
.lk i:nth-child(3){left:0;bottom:0;border-right:none;border-top:none}.lk i:nth-child(4){right:0;bottom:0;border-left:none;border-top:none}
.ans{left:150px;top:690px;display:flex;align-items:center;gap:18px;font-size:50px;font-weight:900;color:#04210f;background:var(--em);padding:16px 34px;
  border-radius:18px;box-shadow:0 0 60px var(--emS);opacity:0}.ans svg{width:56px;height:56px;stroke-width:11}
"""
    js = """
let TX=[],R1=null;
function setup(){TX=[...document.querySelectorAll('.qj')].map(e=>({e,h:e.innerHTML,g:graph(e.textContent)}));
  const r=$('qr1');R1={x:r.offsetLeft,y:r.offsetTop,w:r.offsetWidth,h:r.offsetHeight}}
function seek(t){base(t);
  const a=P(t,0,0.6,'out'); tf($('hd'),`translateY(${(1-a)*90}px) rotateX(${(1-a)*14+4}deg) rotateY(-3deg)`); op($('hd'),clamp(t*5));
  if(S.stage==='passage'){
    const tot=TX.reduce((s,x)=>s+x.g.length,0); let n=Math.round(P(t,S.type0,S.type1-S.type0,'lin')*tot);
    TX.forEach((x,k)=>{const m=Math.min(n,x.g.length); n-=m; if(m>=x.g.length) x.e.innerHTML=x.h; else x.e.textContent=x.g.slice(0,m).join('');
      op($('qe'+k),m>=x.g.length?1:0.0)});
    const sk=$('sk'); if(sk){const u=P(t,S.shikashi,0.35,'back');sk.style.borderColor=`rgba(255,212,0,${u})`;sk.style.background=`rgba(255,212,0,${0.18*u})`;
      sk.style.color=u>0.5?'var(--yl)':'inherit';sk.style.boxShadow=u>0.1?`0 0 ${30*u}px rgba(255,212,0,.5)`:'none'}
  } else {
    op($('qr0'),lerp(1,0.35,P(t,S.lock,0.5))); const u=P(t,S.lock,0.45,'back'); const lk=$('lk');
    Object.assign(lk.style,{left:(R1.x-14)+'px',top:(R1.y-10)+'px',width:(R1.w+28)+'px',height:(R1.h+20)+'px'});
    op(lk,clamp((t-S.lock)*5)); tf(lk,`scale(${lerp(1.3,1,u)})`);
    $('qj1').style.color=u>0.5?'var(--em)':'var(--tx)'; const sk=$('sk'); if(sk){sk.style.color='var(--yl)';sk.style.borderColor='var(--yl)'}
    const b=P(t,S.ans,0.4,'back'); op($('an'),clamp((t-S.ans)*5)); tf($('an'),`scale(${lerp(0.6,1,b)})`);
  }
}
"""
    if stage == "passage":
        cues = [(0.05, "whoosh"), (s["type0"], "type"), (sk, "swipe")]
    else:
        cues = [(s["lock"], "radar_ping"), (s["ans"], "check"), (s["ans"] + 0.1, "reveal")]
    return body, css, js, s, dict(cam=dict(rx=[2, 1], ry=[2, -2], z=[0, 40])), cues


def t_quiz_countdown(p, T, C, A):
    two = _cue(C, "two", 0.34 * T, T, 0.5)
    one = _cue(C, "one", max(two + 0.4, 0.68 * T), T, two + 0.3)
    s = dict(n=[0.0, two, one], end=min(T - 0.1, one + 0.9))
    labs = p.get("labels") or ["A · Tokyo is convenient", "B · High rent pushes young workers out"]
    body = H("""<div class="ly" style="transform:translateZ(-120px)"><div class="ring" id="w0" style="left:960px;top:450px"></div><div class="ring" id="w1" style="left:960px;top:450px"></div>
<div class="ring" id="w2" style="left:960px;top:450px"></div></div>
<div class="ly"><svg class="abs rg" viewBox="0 0 600 600"><circle cx="300" cy="300" r="250" fill="rgba(7,11,20,.7)" stroke="rgba(148,163,184,.2)" stroke-width="16"/>
<circle id="pg" cx="300" cy="300" r="250" fill="none" stroke="var(--em)" stroke-width="16" stroke-linecap="round" transform="rotate(-90 300 300)"/>{{tk}}</svg>
<div class="abs num" id="nm">3</div><div class="abs lab mono" id="lb">THINK…</div>
<div class="abs opt o0" id="o0">{{l0}}</div><div class="abs opt o1" id="o1">{{l1}}</div></div>""", l0=_esc(labs[0]), l1=_esc(labs[1] if len(labs) > 1 else ""),
             tk="".join('<line x1="300" y1="24" x2="300" y2="%d" stroke="%s" stroke-width="5" transform="rotate(%d 300 300)"/>'
                        % (54 if k % 5 == 0 else 42, "rgba(148,163,184,.55)", k * 6) for k in range(60)))
    css = """
.rg{left:660px;top:150px;width:600px;height:600px}
.num{left:660px;top:150px;width:600px;height:600px;display:flex;align-items:center;justify-content:center;font-size:330px;font-weight:900;line-height:1;
  text-shadow:0 0 60px var(--emS)}
.lab{left:660px;width:600px;top:770px;text-align:center;font-size:30px;letter-spacing:.4em;color:var(--dim)}
.opt{top:380px;width:420px;font-size:38px;font-weight:800;line-height:1.25;padding:24px 28px;border-radius:20px;border:2px solid rgba(148,163,184,.3);
  background:rgba(15,23,42,.7)}.o0{left:150px}.o1{right:150px;text-align:right}
"""
    js = """
let L=0;function setup(){const c=$('pg');L=2*Math.PI*250;c.style.strokeDasharray=L}
function seek(t){base(t);
  let k=0; S.n.forEach((t0,i)=>{if(t>=t0)k=i}); const t0=S.n[k]; const nx=k<2?S.n[k+1]:S.end;
  const u=P(t,t0,0.3,'snap'); const nm=$('nm'); nm.textContent=t>=S.end?'!':String(3-k);
  tf(nm,`scale(${lerp(1.7,1,u)})`); mblur(nm,V(t,t0,0.3,'snap')*0.5); nm.style.color=k===2?'var(--yl)':'var(--tx)';
  const rem=clamp(1-(t-t0)/Math.max(0.2,nx-t0)); $('pg').style.strokeDashoffset=L*(1-(2-k+rem)/3);
  $('pg').style.stroke=k===2?'var(--yl)':'var(--em)';
  for(let i=0;i<3;i++) wave($('w'+i),t,S.n[i],0,4);
  const f=P(t,S.end,0.3); op($('lb'),0.6+0.4*Math.sin(t*6)); $('lb').textContent=t>=S.end?'ANSWER…':'THINK…';
  op($('o0'),0.55+0.25*Math.sin(t*5)); op($('o1'),0.55+0.25*Math.sin(t*5+1.5));
  tf($('o0'),`translateX(${(1-P(t,0,0.5))*-60}px)`); tf($('o1'),`translateX(${(1-P(t,0,0.5))*60}px)`); _=f;
}
let _=0;
"""
    cues = [(x, "clock_tick") for x in s["n"]] + [(max(0.1, one - 1.0), "riser"), (s["end"], "hit")]
    return body, css, js, s, dict(cam=dict(rx=[0, 0], ry=[0, 0], z=[0, 80], sway=0.5)), cues


def t_audio_once(p, T, C, A):
    rw = _cue(C, "rewind", 0.55 * T, T, 1.2)
    s = dict(rewind=rw, play0=0.4)
    n = 64
    bars = "".join('<rect class="wb" id="wb%d" x="%d" y="0" width="14" height="10" rx="7"/>' % (k, k * 22) for k in range(n))
    body = H("""<div class="ly"><div class="abs bd glass" id="bd"><span class="lk2">{{lock}}</span><span>{{badge}}</span></div>
<div class="abs wv" id="wv"><svg viewBox="0 0 1400 300" width="1400" height="300"><g transform="translate(0 150)">{{bars}}</g>
<line id="ph" x1="0" y1="10" x2="0" y2="290" stroke="#fff" stroke-width="4"/></svg></div>
<div class="abs ctl" id="ct"><div class="cb" id="rw">{{rwi}}<svg class="abs xx" viewBox="0 0 200 200"><path id="x1" data-draw d="M30 30 L170 170"/><path id="x2" data-draw d="M170 30 L30 170"/></svg></div>
<div class="cb pl">{{pli}}</div><div class="cl mono" id="cl">{{t1}}</div></div><div class="abs nr" id="nr">{{t2}}</div></div>""",
             lock=icon("lock"), badge=_esc(p.get("badge", "1x PLAY ONLY")), bars=bars, rwi=icon("rewind"), pli=icon("play"),
             t1=_esc(p.get("title", "CHOUKAI · AUDIO PLAYS ONCE")), t2=_esc(p.get("no_rewind", "NO REWIND")))
    css = """
.bd{left:690px;top:120px;padding:20px 40px;display:flex;align-items:center;gap:20px;font-size:56px;font-weight:900;color:var(--yl);border-color:rgba(255,212,0,.5);
  box-shadow:0 0 50px rgba(255,212,0,.25)}.lk2{width:64px;height:64px;display:inline-block}.lk2 svg{width:64px;height:64px;stroke-width:8}
.wv{left:260px;top:280px}.wb{fill:var(--dim)}
.ctl{left:560px;top:620px;display:flex;align-items:center;gap:40px}
.cb{position:relative;width:150px;height:150px;border-radius:50%;border:4px solid rgba(148,163,184,.4);display:flex;align-items:center;justify-content:center;color:#e2e8f0;background:rgba(15,23,42,.7)}
.cb svg{width:80px;height:80px;stroke-width:7}.cb.pl{border-color:var(--em);color:var(--em);box-shadow:0 0 40px var(--emS)}
.xx{left:-25px;top:-25px;width:200px!important;height:200px!important;fill:none;stroke:var(--cr);stroke-width:16!important;stroke-linecap:round}
.cl{font-size:30px;letter-spacing:.18em;color:var(--dim);max-width:520px}
.nr{left:560px;top:790px;font-size:44px;font-weight:900;color:var(--cr);letter-spacing:.18em;opacity:0}
"""
    js = """
let WB=[];function setup(){WB=[...document.querySelectorAll('.wb')]}
function seek(t){base(t);
  const a=P(t,0,0.6,'back'); op($('bd'),clamp(t*5)); tf($('bd'),`scale(${lerp(0.6,1,a)})`);
  const prog=P(t,S.play0,T-S.play0,'lin'); const x=prog*1400; $('ph').setAttribute('x1',x); $('ph').setAttribute('x2',x);
  WB.forEach((b,k)=>{const r=rng(k*13+1);const amp=(0.25+0.75*Math.abs(Math.sin(k*0.37+r()*3)))*(0.55+0.45*Math.sin(t*7+k*0.9+r()*6));
    const h=Math.max(10,amp*250*clamp(t*2)); b.setAttribute('height',h); b.setAttribute('y',-h/2);
    b.style.fill=(k*22<x)?'var(--em)':'rgba(148,163,184,.45)'});
  op($('ct'),P(t,0.3,0.5)); draw($('x1'),P(t,S.rewind,0.25,'snap')); draw($('x2'),P(t,S.rewind+0.1,0.25,'snap'));
  const [sx,sy]=shk(t,S.rewind,10,0.4); tf($('rw'),`translate(${sx}px,${sy}px)`); $('rw').style.borderColor=t>S.rewind?'var(--cr)':'rgba(148,163,184,.4)';
  op($('nr'),P(t,S.rewind+0.3,0.4));
}
"""
    cues = [(0.2, "radar_ping"), (rw, "denied"), (rw + 0.05, "stamp")]
    return body, css, js, s, dict(cam=dict(rx=[3, 1], ry=[-4, 4], z=[0, 50])), cues


def t_choice_scan(p, T, C, A):
    sc = _cue(C, "scan", 0.35 * T, T, 1.0)
    ky = _cue(C, "keys", max(sc + 2.4, 0.7 * T), T, sc + 1.0)
    ch = p.get("choices") or [{"jp": "駅の前で待つ", "en": "wait in front of the station"}, {"jp": "バスで行く", "en": "go by bus"},
                              {"jp": "3時に会う", "en": "meet at 3 o'clock"}, {"jp": "電話をかける", "en": "make a phone call"}]
    keys = p.get("keys") or ["駅 · STATION", "バス · BUS", "3時 · 3:00", "電話 · PHONE"]
    step = max(0.4, min(1.0, (ky - sc - 0.3) / max(1, len(ch))))
    s = dict(scan=sc, keys=ky, step=step, n=len(ch))
    rows = "".join(H('<div class="cr" id="cr{{k}}"><span class="cn mono">{{n}}</span><span class="cj jp">{{jp}}</span><span class="ce">{{en}}</span>'
                     '<span class="ce2" id="ey{{k}}">{{eye}}</span></div>', k=k, n=k + 1, jp=_esc(c.get("jp", "")), en=_esc(c.get("en", "")),
                     eye=icon("eye")) for k, c in enumerate(ch))
    kk = "".join('<div class="ky jp" id="ky%d">%s</div>' % (k, _esc(x)) for k, x in enumerate(keys))
    body = H("""<div class="ly"><div class="abs nar glass" id="nr"><span class="kick">{{kick}}</span><svg viewBox="0 0 360 60" width="360" height="60">{{wave}}</svg></div>
<div class="abs pap" id="pp">{{rows}}<div class="bm" id="bm"></div></div><div class="abs kys">{{kk}}</div></div>""",
             kick=_esc(p.get("kicker", "▶ EXAMPLE QUESTION PLAYING")), rows=rows, kk=kk,
             wave="".join('<rect class="nw" x="%d" y="20" width="8" height="20" rx="4"/>' % (k * 14) for k in range(26)))
    css = """
.nar{left:330px;top:110px;width:1260px;padding:22px 36px;display:flex;justify-content:space-between;align-items:center}.nw{fill:var(--em)}
.pap{left:330px;top:240px;width:1260px;padding:26px 36px;border-radius:20px;background:linear-gradient(170deg,#e9eef6,#d5dce8);color:#0f172a;
  box-shadow:0 40px 90px rgba(0,0,0,.55)}
.cr{position:relative;display:flex;align-items:center;gap:26px;padding:16px 18px;border-radius:12px;margin:4px 0}
.cn{width:60px;height:60px;border-radius:50%;border:3px solid #0f172a;display:inline-flex;align-items:center;justify-content:center;font-size:30px;font-weight:700}
.cj{font-size:46px;font-weight:900;width:420px}.ce{font-size:30px;font-weight:600;color:#475569;flex:1}
.ce2{width:56px;height:56px;color:#047857;opacity:0}.ce2 svg{width:56px;height:56px;stroke-width:7}
.bm{position:absolute;left:0;right:0;height:96px;top:0;border-radius:12px;background:linear-gradient(90deg,rgba(0,230,118,0),rgba(0,230,118,.30),rgba(0,230,118,0));
  border:3px solid var(--em);opacity:0}
.kys{left:330px;top:720px;width:1260px;display:flex;justify-content:space-between}
.ky{font-size:38px;font-weight:900;color:#04210f;background:var(--em);padding:12px 26px;border-radius:14px;box-shadow:0 0 36px var(--emS);opacity:0}
"""
    js = """
let RW=[];function setup(){RW=[...document.querySelectorAll('.cr')].map(e=>({y:e.offsetTop,h:e.offsetHeight}))}
function seek(t){base(t);
  op($('nr'),P(t,0,0.5)); document.querySelectorAll('.nw').forEach((r,k)=>{const h=8+30*Math.abs(Math.sin(t*8+k*0.7));r.setAttribute('height',h);r.setAttribute('y',30-h/2)});
  const a=P(t,0.1,0.6,'out'); op($('pp'),a); tf($('pp'),`translateY(${(1-a)*80}px) rotateX(${lerp(22,12,a)}deg)`);
  const u=(t-S.scan)/S.step; const k=Math.max(0,Math.min(S.n-1,Math.floor(u))); const bm=$('bm');
  if(RW.length){const r0=RW[k],r1=RW[Math.min(S.n-1,k+1)];const f=P(u-k,0.6,0.4,'inout');bm.style.top=(lerp(r0.y,r1.y,u<S.n-1?f:0))+'px';bm.style.height=r0.h+'px'}
  op(bm,t>S.scan&&t<S.keys+0.3?1:0);
  for(let i=0;i<S.n;i++){op($('ey'+i),P(t,S.scan+i*S.step+0.3,0.3))}
  for(let i=0;$('ky'+i);i++){const q=P(t,S.keys+i*0.18,0.4,'back');op($('ky'+i),clamp((t-S.keys-i*0.18)*5));tf($('ky'+i),`translateY(${(1-q)*-60}px) scale(${lerp(0.6,1,q)})`)}
}
"""
    cues = [(sc + k * step, "radar_ping") for k in range(len(ch))] + [(ky + k * 0.18, "pop") for k in range(len(keys))]
    return body, css, js, s, dict(cam=dict(rx=[2, 1], ry=[3, -3], z=[0, 40])), cues


def t_shorthand_notepad(p, T, C, A):
    sh = _cue(C, "short", 0.4 * T, T, 1.6)
    cx = _cue(C, "cross", max(sh + 2.0, 0.72 * T), T, sh + 1.0)
    sent = p.get("sentence") or "駅の前で三時に会いましょうと先生が言いました"
    notes = p.get("notes") or ["3:00", "→ 駅", "bus ✕", "2 ✕"]
    s = dict(write1=max(1.0, sh - 1.4), short=sh, notes=[sh + 0.4 + k * 0.45 for k in range(len(notes))], cross=cx)
    nn = "".join('<div class="nt mono" id="nt%d">%s</div>' % (k, _esc(x)) for k, x in enumerate(notes))
    ops = "".join('<div class="oo" id="oo%d"><span>%d</span><svg viewBox="0 0 100 100"><path id="os%d" data-draw d="M8 52 L92 48"/></svg></div>' % (k, k + 1, k)
                  for k in range(4))
    body = H("""<div class="ly"><div class="abs pad" id="pd"><div class="rings">{{rg}}</div>
<div class="pg" id="pg1"><div class="ph2 mono">NOTES · FULL SENTENCE</div><div class="fs jp" id="fs"></div><div class="slow" id="sl">TOO SLOW ✕</div>
<svg class="abs strike" viewBox="0 0 900 120"><path id="sk" data-draw d="M10 70 L890 50"/></svg></div>
<div class="pg pg2" id="pg2"><div class="ph2 mono">NOTES · SYMBOLS ONLY</div><div class="nts">{{nn}}</div>
<svg class="abs arr" viewBox="0 0 400 200"><path id="ar1" data-draw d="M20 150 C120 40 260 40 370 120"/><path id="ar2" data-draw d="M330 100 L370 120 L340 160"/></svg></div></div>
<div class="abs opts glass" id="op"><div class="kick">OPTIONS</div>{{ops}}</div><div class="abs tmb" id="tb"><div class="tf" id="tf"></div></div></div>""",
             rg="".join("<i></i>" for _ in range(9)), nn=nn, ops=ops)
    css = """
.pad{left:220px;top:130px;width:980px;height:680px;perspective:1600px}
.rings{position:absolute;left:60px;right:60px;top:-18px;display:flex;justify-content:space-between;z-index:3}
.rings i{width:22px;height:46px;border-radius:11px;border:5px solid #94a3b8;background:#0b1220}
.pg{position:absolute;inset:0;border-radius:18px;color:#0f172a;padding:56px 50px;box-shadow:0 40px 90px rgba(0,0,0,.55);
  background-color:#f1f5f9;background-image:repeating-linear-gradient(180deg,transparent 0 62px,rgba(59,130,246,.18) 62px 64px),linear-gradient(175deg,#f8fafc,#e2e8f0);
  transform-origin:50% 0;backface-visibility:hidden}
.ph2{font-size:22px;letter-spacing:.2em;color:#64748b}
.fs{font-size:50px;font-weight:700;line-height:1.6;margin-top:30px;min-height:170px;font-family:'Noto Sans JP',sans-serif;color:#1e293b}
.slow{display:inline-block;margin-top:40px;font-size:56px;font-weight:900;color:var(--cr);border:6px solid var(--cr);border-radius:14px;padding:4px 24px;opacity:0}
.strike{left:40px;top:120px;width:900px;height:120px;fill:none;stroke:var(--cr);stroke-width:12;stroke-linecap:round}
.nts{display:grid;grid-template-columns:1fr 1fr;gap:30px 40px;margin-top:40px}
.nt{font-size:84px;font-weight:700;color:#0f172a;opacity:0}
.arr{left:420px;top:330px;width:400px;height:200px;fill:none;stroke:#047857;stroke-width:9;stroke-linecap:round;stroke-linejoin:round}
.opts{left:1290px;top:200px;width:420px;padding:30px 40px}
.oo{position:relative;font-size:64px;font-weight:900;margin-top:18px;width:120px}
.oo svg{position:absolute;left:-10px;top:0;width:140px;height:80px;fill:none;stroke:var(--cr);stroke-width:12;stroke-linecap:round}
.tmb{left:1290px;top:700px;width:420px;height:22px;border-radius:11px;background:rgba(148,163,184,.2);overflow:hidden}.tf{height:100%;width:0;background:var(--cr)}
"""
    js = """
function seek(t){base(t);
  const a=P(t,0,0.6,'out'); tf($('pd'),`translateY(${(1-a)*80}px) rotateX(${lerp(24,14,a)}deg) rotateZ(-2deg)`); op($('pd'),clamp(t*5));
  typ($('fs'),D.sent,P(t,0.4,S.write1+1.4,'lin')*0.55);
  op($('sl'),P(t,S.write1,0.3)); draw($('sk'),P(t,S.write1+0.2,0.3,'snap'));
  $('tf').style.width=(clamp((t-0.3)/(S.short-0.3))*100)+'%'; $('tf').style.background=t>S.short?'var(--em)':'var(--cr)';
  const fl=P(t,S.short-0.1,0.5,'inout'); tf($('pg1'),`rotateX(${-170*fl}deg)`); op($('pg1'),1-0.6*fl); op($('pg2'),fl>0.4?1:0);
  S.notes.forEach((t0,k)=>{const u=P(t,t0,0.3,'back');op($('nt'+k),clamp((t-t0)*6));tf($('nt'+k),`scale(${lerp(1.5,1,u)}) rotate(${(1-u)*-8}deg)`)});
  draw($('ar1'),P(t,S.notes[1]||S.short,0.5,'inout')); draw($('ar2'),P(t,(S.notes[1]||S.short)+0.4,0.25));
  op($('op'),P(t,0.4,0.5));
  [0,1,3].forEach((k,i)=>draw($('os'+k),P(t,S.cross+i*0.35,0.22,'snap')));
  const k2=$('oo2'); const c=P(t,S.cross+1.1,0.3,'back'); k2.style.color=c>0.5?'var(--em)':'var(--tx)'; tf(k2,`scale(${1+0.25*c})`);
}
"""
    cues = [(0.4, "type"), (s["write1"], "denied"), (sh, "paper_flip")] + [(x, "marker") for x in s["notes"]] + \
           [(cx + i * 0.35, "swipe") for i in range(3)] + [(cx + 1.1, "check")]
    return body, css, js, s, dict(sent=sent, cam=dict(rx=[2, 0], ry=[-3, 3], z=[0, 40])), cues


def t_three_second_rule(p, T, C, A):
    gs = _cue(C, "guess", 0.5 * T, T, 1.6)
    fg = _cue(C, "forget", max(gs + 1.0, 0.75 * T), T, gs + 0.5)
    c0 = max(0.4, gs - 3.0)
    s = dict(c0=c0, guess=gs, forget=fg)
    body = H("""<div class="ly" style="transform:translateZ(-100px)"><div class="abs rad2"><div class="rr2"></div><div class="rr2 b"></div><div class="sw2" id="sw"></div></div></div>
<div class="ly"><svg class="abs rg2" viewBox="0 0 520 520"><circle cx="260" cy="260" r="220" fill="rgba(7,11,20,.75)" stroke="rgba(148,163,184,.2)" stroke-width="14"/>
<circle id="pg" cx="260" cy="260" r="220" fill="none" stroke="var(--em)" stroke-width="14" stroke-linecap="round" transform="rotate(-90 260 260)"/></svg>
<div class="abs n3" id="n3">3</div><div class="abs n3l mono" id="nl">SECONDS</div>
<div class="abs qc glass" id="qc"><div class="kick" style="color:var(--cr)">{{q}}</div><div class="qq">Missed it?</div>
<div class="gs" id="gs">{{ck}} BEST GUESS → 2</div></div>
<div class="abs fg" id="fg">FORGET IT {{ck}}</div><div class="abs nx glass" id="nx"><span class="kick">NEXT</span> <b>QUESTION 4 ▶</b></div></div>""",
             q=_esc(p.get("question", "QUESTION 3")), ck=icon("check"))
    css = """
.rad2{left:560px;top:450px;width:0;height:0}.rr2{position:absolute;width:760px;height:760px;transform:translate(-50%,-50%);border-radius:50%;border:2px solid var(--emS)}
.rr2.b{width:1100px;height:1100px;opacity:.5}
.sw2{position:absolute;width:1100px;height:1100px;transform:translate(-50%,-50%);border-radius:50%;
  background:conic-gradient(from 0deg,rgba(0,0,0,0) 0deg,rgba(0,0,0,0) 310deg,var(--emS) 358deg,rgba(0,0,0,0) 360deg)}
.rg2{left:300px;top:190px;width:520px;height:520px}
.n3{left:300px;top:190px;width:520px;height:520px;display:flex;align-items:center;justify-content:center;font-size:300px;font-weight:900;line-height:1}
.n3l{left:300px;width:520px;top:610px;text-align:center;font-size:26px;letter-spacing:.4em;color:var(--dim)}
.qc{left:1000px;top:200px;width:700px;padding:36px 44px}.qq{font-size:60px;font-weight:900;margin-top:12px}
.gs{display:inline-flex;align-items:center;gap:14px;margin-top:26px;font-size:44px;font-weight:900;color:var(--yl);opacity:0}.gs svg{width:50px;height:50px;stroke-width:10}
.fg{left:1000px;top:520px;display:flex;align-items:center;gap:18px;font-size:76px;font-weight:900;color:var(--em);text-shadow:0 0 40px var(--emS);opacity:0}
.fg svg{width:80px;height:80px;stroke-width:10}
.nx{left:1000px;top:660px;padding:18px 30px;font-size:40px;opacity:0}
"""
    js = """
let L=0;function setup(){L=2*Math.PI*220;$('pg').style.strokeDasharray=L}
function seek(t){base(t);
  tf($('sw'),`translate(-50%,-50%) rotate(${t*140}deg)`);
  const el=clamp((t-S.c0)/3); const n=Math.max(1,3-Math.floor((t-S.c0)));
  $('n3').textContent=t<S.c0?'3':(el>=1?'0':String(n)); const u=P((t-S.c0)%1,0,0.25,'snap');
  tf($('n3'),`scale(${t>S.c0&&el<1?lerp(1.4,1,u):1})`); $('n3').style.color=el>=1?'var(--yl)':'var(--tx)';
  $('pg').style.strokeDashoffset=L*el; op($('qc'),P(t,0.2,0.5)); tf($('qc'),`translateX(${(1-P(t,0.2,0.6))*80}px)`);
  const g=P(t,S.guess,0.35,'back'); op($('gs'),clamp((t-S.guess)*5)); tf($('gs'),`scale(${lerp(0.6,1,g)})`);
  const f=P(t,S.forget,0.6,'in'); tf($('qc'),`translateX(${(1-P(t,0.2,0.6))*80+f*900}px) rotate(${f*12}deg)`); op($('qc'),P(t,0.2,0.5)*(1-f));
  const fg=P(t,S.forget,0.4,'back'); op($('fg'),clamp((t-S.forget)*5)); tf($('fg'),`scale(${lerp(0.5,1,fg)})`);
  op($('nx'),P(t,S.forget+0.5,0.4));
}
"""
    cues = [(c0 + k, "clock_tick") for k in range(3)] + [(gs, "check"), (fg, "whoosh"), (fg + 0.5, "pop")]
    return body, css, js, s, dict(cam=dict(rx=[2, 1], ry=[-3, 3], z=[0, 40])), cues


def t_panic_domino(p, T, C, A):
    rs = _cue(C, "reset", 0.62 * T, T, 1.5)
    s = dict(fall=[0.4 + k * min(0.9, (rs - 0.8) / 3) for k in range(3)], reset=rs)
    qs = ["Q3", "Q4", "Q5"]
    top = "".join(H('<div class="dm" id="d{{k}}"><div class="dq">{{q}}</div><div class="ds">{{s}}</div></div>', k=k, q=q, s=["still thinking…", "start missed", "lost too"][k])
                  for k, q in enumerate(qs))
    bot = "".join(H('<div class="gm" id="g{{k}}"><div class="dq">{{q}}</div><div class="ds">{{s}}</div><div class="gi">{{ic}}</div></div>', k=k, q=q,
                    s=["guessed · let go", "caught it", "caught it"][k], ic=icon("check") if k else icon("timer")) for k, q in enumerate(qs))
    body = H("""<div class="ly"><div class="abs lane l1" id="l1"><div class="lh" style="color:var(--cr)">✕ PANIC</div><div class="row">{{top}}</div></div>
<div class="abs lane l2" id="l2"><div class="lh" style="color:var(--em)">✓ 3-SECOND RESET</div><div class="row">{{bot}}</div></div></div>""", top=top, bot=bot)
    css = """
.lane{left:160px;width:1600px;padding:26px 40px;border-radius:26px;border:2px solid rgba(148,163,184,.2);background:rgba(15,23,42,.6)}
.l1{top:110px}.l2{top:470px}.lh{font-size:38px;font-weight:900;letter-spacing:.14em}
.row{display:flex;gap:60px;margin-top:20px;perspective:1200px}
.dm,.gm{position:relative;width:420px;height:200px;border-radius:22px;padding:24px 30px;transform-origin:100% 100%;border:3px solid rgba(148,163,184,.35);background:#0f172a}
.dq{font-size:84px;font-weight:900;line-height:1}.ds{font-size:30px;font-weight:700;color:var(--dim);margin-top:12px}
.gi{position:absolute;right:26px;top:26px;width:70px;height:70px}.gi svg{width:70px;height:70px;stroke-width:9}
"""
    js = """
function seek(t){base(t);
  op($('l1'),P(t,0,0.4)); op($('l2'),P(t,S.reset-0.6,0.5));
  S.fall.forEach((t0,k)=>{const e=$('d'+k);const u=P(t,t0,0.45,'in');const red=t>t0;
    tf(e,`rotate(${u*16}deg) translateY(${u*24}px)`); e.style.borderColor=red?'var(--cr)':'rgba(148,163,184,.35)';
    e.style.background=red?'rgba(127,29,29,.55)':'#0f172a'; e.style.boxShadow=red?'0 0 40px var(--crS)':'none'});
  [0,1,2].forEach(k=>{const e=$('g'+k);const t0=S.reset+k*0.45;const u=P(t,t0,0.4,'back');op(e,clamp((t-t0+0.3)*3));
    tf(e,`translateY(${(1-u)*40}px)`); const c=k?'var(--em)':'var(--yl)'; e.style.borderColor=t>t0?c:'rgba(148,163,184,.35)';
    e.querySelector('.gi').style.color=c; e.style.boxShadow=t>t0?(k?'0 0 40px var(--emS)':'0 0 30px rgba(255,212,0,.3)'):'none'});
}
"""
    cues = [(x, "thud") for x in s["fall"]] + [(rs + k * 0.45, "check") for k in range(3)]
    return body, css, js, s, dict(cam=dict(rx=[3, 1], ry=[-2, 2], z=[0, 40])), cues


def t_omr_sheet(p, T, C, A):
    mode = p.get("mode", "stop")
    n = 20
    st = _cue(C, "stop", 0.58 * T, T, 1.5)
    s = dict(mode=mode, stop=st, fill0=0.6, fill1=max(1.5, 0.78 * T), n=n)
    ans = [(k * 7 + 3) % 4 for k in range(n)]
    rows = "".join('<div class="br" id="br%d"><span class="bq mono">%02d</span>%s</div>' % (
        k, k + 1, "".join('<i class="bb" id="b%d_%d"></i>' % (k, j) for j in range(4))) for k in range(n))
    book = "".join('<div class="bk2"><span class="mono">%02d</span> %s</div>' % (
        k + 1, "".join('<b class="ci%s" id="c%d_%d">%d</b>' % (" a" if j == ans[k] else "", k, j, j + 1) for j in range(4))) for k in range(10))
    body = H("""<div class="ly"><div class="abs bk glass" id="bk"><div class="kick">QUESTION BOOKLET</div>{{book}}</div>
<div class="abs omr" id="om"><div class="oh mono">OMR ANSWER SHEET · 解答用紙</div><div class="cols">{{rows}}</div></div>
<div class="abs side2" id="sd"><div class="tmr mono" id="tm">{{timer}}</div><div class="cnt" id="cn"></div></div>
</div><div class="ly" style="transform:translateZ(260px)"><div class="abs bz" id="bz"><div class="siren" id="sr"></div>STOP WRITING!</div></div>
<div class="abs flash" id="fl"></div>""",
             book=book, rows=rows, timer=_esc(p.get("timer", "02:00")))
    css = """
.bk{left:130px;top:140px;width:560px;padding:26px 30px}
.bk2{font-size:30px;font-weight:700;margin-top:10px;display:flex;gap:14px;align-items:center}
.bk2 b{width:46px;height:46px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;font-size:26px;border:3px solid transparent}
.omr{left:760px;top:110px;width:720px;height:740px;border-radius:16px;background:linear-gradient(170deg,#fff7ed,#fde2cc);color:#7c2d12;padding:26px 34px;
  box-shadow:0 40px 90px rgba(0,0,0,.55);transform:rotateY(-10deg) rotateX(8deg)}
.oh{font-size:20px;letter-spacing:.16em;border-bottom:2px solid #fb923c;padding-bottom:8px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:0 40px;margin-top:12px}
.br{display:flex;align-items:center;gap:12px;height:62px}.bq{font-size:22px;width:36px}
.bb{display:inline-block;width:42px;height:28px;border-radius:14px;border:3px solid #fb923c;position:relative}
.bb.f{background:#1f2937;border-color:#1f2937}.bb.r{border-color:#ef4444;box-shadow:0 0 12px rgba(239,68,68,.8)}
.side2{left:1530px;top:150px;width:330px;text-align:center}
.tmr{font-size:96px;font-weight:700}.cnt{position:absolute;left:0;right:0;top:480px;font-size:48px;font-weight:900;line-height:1.2}
.bz{left:0;right:0;top:390px;margin:0 auto;width:1300px;text-align:center;font-size:150px;font-weight:900;color:#fff;background:var(--cr);border-radius:28px;
  padding:20px 0;box-shadow:0 0 120px var(--cr);opacity:0;letter-spacing:.02em}
.siren{position:absolute;left:50%;top:-80px;width:120px;height:60px;margin-left:-60px;border-radius:60px 60px 0 0;background:#fecaca;box-shadow:0 0 60px #ef4444}
.flash{inset:0;background:rgba(239,68,68,.35);opacity:0}
"""
    js = """
const ANS=D.ans;
function seek(t){base(t);
  op($('bk'),P(t,0,0.5)); op($('om'),P(t,0.1,0.5)); tf($('bk'),`translateX(${(1-P(t,0,0.6))*-80}px) rotateY(8deg)`);
  if(S.mode==='stop'){
    for(let k=0;k<10;k++){const e=$('c'+k+'_'+ANS[k]);const on=t>0.5+k*0.28;e.style.borderColor=on?'var(--em)':'transparent'}
    const hit=t>=S.stop; op($('bz'),hit?(0.75+0.25*Math.sin((t-S.stop)*30)):0); tf($('bz'),`scale(${lerp(1.5,1,P(t,S.stop,0.25,'snap'))})`);
    op($('fl'),hit?0.6*Math.max(0,Math.sin((t-S.stop)*12)):0);
    for(let k=0;k<D.n;k++)for(let j=0;j<4;j++){$('b'+k+'_'+j).className='bb'+(hit&&j===0?' r':'')}
    $('tm').textContent=hit?'00:00':'00:'+pad(Math.max(0,(S.stop-t)*6)); $('tm').style.color=hit||S.stop-t<1.5?'var(--cr)':'var(--tx)';
    $('cn').innerHTML=hit?`<span style="color:var(--cr)">${D.blank} ANSWERS<br>STILL BLANK</span>`:'filling<br>at the end…';
    if(hit){const [sx,sy]=shk(t,S.stop,14,0.5);tf($('om'),`translate(${sx}px,${sy}px) rotateY(-10deg) rotateX(8deg)`)}
  } else {
    const u=P(t,S.fill0,S.fill1-S.fill0,'lin'); const done=Math.floor(u*D.n+1e-6);
    for(let k=0;k<D.n;k++)for(let j=0;j<4;j++){$('b'+k+'_'+j).className='bb'+(k<done&&j===ANS[k]?' f':'')}
    const left=Math.max(0,120-u*110); $('tm').textContent=pad(left/60)+':'+pad(left%60); $('tm').style.color=left<30?'var(--cr)':'var(--tx)';
    $('cn').innerHTML=done>=D.n?'<span style="color:var(--em)">20/20<br>NO BLANKS ✓</span>':`${done}/${D.n}<br>filled`;
  }
}
"""
    if mode == "stop":
        cues = [(0.5 + k * 0.28, "tick") for k in range(10)] + [(st, "buzzer"), (st + 0.05, "card_slam")]
    else:
        cues = [(s["fill0"] + (s["fill1"] - s["fill0"]) * k / n, "tick") for k in range(0, n, 2)] + [(s["fill1"], "check")]
    return body, css, js, s, dict(ans=ans, n=n, blank=int(p.get("blank", 20)), cam=dict(rx=[2, 1], ry=[-3, 3], z=[0, 40])), cues


def t_countdown_72h(p, T, C, A):
    cr = _cue(C, "cram", 0.45 * T, T, 1.4)
    hours = int(p.get("hours", 72))
    s = dict(close=0.8, cram=cr, hours=hours)
    kj = p.get("kanji") or ["語", "績", "険", "訳", "環", "義", "費", "製", "績", "論"]
    chips = "".join('<div class="kc jp" id="kc%d">%s</div>' % (k, _esc(x)) for k, x in enumerate(kj))
    body = H("""<div class="ly"><div class="abs clk mono" id="ck">72:00:00</div><div class="abs cl2 mono">HOURS · MINUTES · SECONDS LEFT</div>
<div class="abs bkw" id="bw"><div class="bkb"></div><div class="bkc" id="bc"><div class="bct">NEW<br>TEXTBOOK</div></div><div class="bkx" id="bx">{{cx}}</div>
<div class="bkl">CLOSE IT</div></div>
<div class="abs cram" id="cm"><div class="kick" style="color:var(--cr)">{{n}} NEW KANJI THE NIGHT BEFORE?</div><div class="kcs">{{chips}}</div>
<div class="eq" id="eq">= STRESS + CONFUSION</div></div></div>""", cx=icon("cross"), n=int(p.get("kanji_count", 50)), chips=chips)
    css = """
.clk{left:0;right:0;top:120px;text-align:center;font-size:200px;font-weight:700;letter-spacing:.04em;color:var(--tx);text-shadow:0 0 50px var(--emS)}
.cl2{left:0;right:0;top:350px;text-align:center;font-size:24px;letter-spacing:.4em;color:var(--dim)}
.bkw{left:260px;top:440px;width:520px;height:360px;perspective:1400px}
.bkb{position:absolute;left:0;top:0;width:520px;height:340px;border-radius:14px;background:linear-gradient(90deg,#334155,#1e293b);box-shadow:0 30px 60px rgba(0,0,0,.6)}
.bkc{position:absolute;left:260px;top:0;width:260px;height:340px;border-radius:0 14px 14px 0;background:linear-gradient(120deg,#0ea5e9,#1d4ed8);transform-origin:0 50%;
  display:flex;align-items:center;justify-content:center;backface-visibility:visible}
.bct{font-size:40px;font-weight:900;text-align:center;line-height:1.1}
.bkx{position:absolute;left:330px;top:70px;width:200px;height:200px;color:var(--cr);opacity:0}.bkx svg{width:200px;height:200px;stroke-width:12}
.bkl{position:absolute;left:0;top:356px;width:520px;text-align:center;font-size:36px;font-weight:900;color:var(--em);letter-spacing:.2em}
.cram{left:900px;top:440px;width:820px}
.kcs{display:flex;flex-wrap:wrap;gap:14px;margin-top:22px}
.kc{width:86px;height:86px;border-radius:14px;background:rgba(239,68,68,.15);border:2px solid var(--cr);display:flex;align-items:center;justify-content:center;
  font-size:50px;font-weight:900;color:#fecaca}
.eq{margin-top:26px;font-size:50px;font-weight:900;color:var(--cr);opacity:0}
"""
    js = """
let KC=[];function setup(){KC=[...document.querySelectorAll('.kc')].map((e,k)=>({e,r:rng(k+3)}))}
function seek(t){base(t);
  const left=Math.max(0,S.hours*3600-t*1500); const h=Math.floor(left/3600),m=Math.floor(left%3600/60),sc=Math.floor(left%60);
  $('ck').textContent=pad(h)+':'+pad(m)+':'+pad(sc); op($('ck'),P(t,0,0.4));
  op($('bw'),P(t,0.2,0.5)); const c=P(t,S.close,0.7,'inout'); tf($('bc'),`rotateY(${lerp(-165,0,c)}deg)`);
  op($('bx'),P(t,S.close+0.7,0.3)); tf($('bx'),`scale(${lerp(1.6,1,P(t,S.close+0.7,0.3,'snap'))})`);
  op($('cm'),P(t,S.cram-0.5,0.4));
  KC.forEach((o,k)=>{const t0=S.cram-0.4+k*0.08;const u=P(t,t0,0.35,'back');op(o.e,clamp((t-t0)*6));
    const x=P(t,S.cram+1.2,0.6,'in');tf(o.e,`scale(${u*(1-0.4*x)}) translate(${x*(o.r()-.5)*40}px,${x*60}px) rotate(${x*(o.r()-.5)*60}deg)`);
    o.e.style.opacity=clamp((t-t0)*6)*(1-0.7*x)});
  op($('eq'),P(t,S.cram+1.0,0.4));
}
"""
    cues = [(float(k), "clock_tick") for k in range(int(min(T, 4)))] + [(s["close"] + 0.7, "thud"), (cr, "stamp"), (cr + 1.0, "hit")]
    return body, css, js, s, dict(cam=dict(rx=[2, 1], ry=[-2, 2], z=[0, 50])), cues


def t_sleep_battery(p, T, C, A):
    hr = _cue(C, "hours", 0.55 * T, T, 1.5)
    dr = _cue(C, "drink", max(hr + 1.5, 0.82 * T), T, hr + 0.8)
    s = dict(nodes=0.6, charge0=0.8, hours=hr, drink=dr, frm=float(p.get("from", 25)))
    pts = [(120, 160), (210, 90), (300, 150), (250, 250), (150, 270), (330, 260), (200, 190), (100, 220)]
    links = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 6), (6, 3), (2, 5), (5, 3), (6, 7), (7, 4)]
    svgl = "".join('<path id="ln%d" data-draw d="M%d %d L%d %d"/>' % (k, pts[a][0], pts[a][1], pts[b][0], pts[b][1]) for k, (a, b) in enumerate(links))
    svgn = "".join('<circle class="nd" id="nd%d" cx="%d" cy="%d" r="11"/>' % (k, x, y) for k, (x, y) in enumerate(pts))
    body = H("""<div class="ly"><div class="abs brn" id="br"><svg viewBox="0 0 440 360" width="560" height="460">
<path d="M210 30 C150 0 70 30 72 90 C20 110 18 190 60 220 C40 290 110 340 170 314 C190 340 210 340 210 340 Z M230 30 C290 0 370 30 368 90 C420 110 422 190 380 220
C400 290 330 340 270 314 C250 340 230 340 230 340 Z" fill="rgba(0,230,118,.06)" stroke="var(--em)" stroke-width="5" class="neon" style="color:var(--em)"/>
<g stroke="var(--em)" stroke-width="4" stroke-linecap="round" fill="none">{{l}}</g><g>{{n}}</g></svg><div class="bl2">{{bt}}</div></div>
<div class="abs bat" id="bt"><div class="bbody"><div class="bfill" id="bf"></div><div class="bpct" id="bp">25%</div><div class="bbolt" id="bb">{{bolt}}</div></div><div class="btip"></div></div>
<div class="abs hrs" id="hr"><span class="moon">{{moon}}</span><span>{{hours}}</span></div>
<div class="abs dk" id="dk"><div class="can"><div class="cnl">ENERGY</div></div><div class="dkt">ALL-NIGHTER</div>
<svg class="abs dx" viewBox="0 0 300 300"><path id="dx1" data-draw d="M20 20 L280 280"/><path id="dx2" data-draw d="M280 20 L20 280"/></svg></div></div>""",
             l=svgl, n=svgn, bt=_esc(p.get("brain_label", "CONNECTS MEMORIES WHILE YOU SLEEP")), bolt=icon("bolt"), moon=icon("moon"),
             hours=_esc(p.get("hours_label", "7–8 HOURS OF REAL SLEEP")))
    css = """
.brn{left:120px;top:150px;width:560px}.nd{fill:#fff;opacity:0}
.bl2{font-size:30px;font-weight:800;letter-spacing:.08em;color:var(--em);margin-top:10px;text-align:center}
.bat{left:800px;top:220px;display:flex;align-items:center}
.bbody{position:relative;width:760px;height:300px;border-radius:40px;border:10px solid #cbd5e1;padding:16px;background:rgba(15,23,42,.6)}
.bfill{height:100%;width:25%;border-radius:22px;background:var(--cr)}
.bpct{position:absolute;left:0;right:0;top:0;bottom:0;display:flex;align-items:center;justify-content:center;font-size:120px;font-weight:900;text-shadow:0 6px 30px rgba(0,0,0,.6)}
.bbolt{position:absolute;right:30px;top:30px;width:90px;height:90px;color:var(--yl)}.bbolt svg{width:90px;height:90px}
.btip{width:36px;height:120px;border-radius:0 14px 14px 0;background:#cbd5e1}
.hrs{left:800px;top:570px;display:flex;align-items:center;gap:20px;font-size:64px;font-weight:900;color:var(--em);text-shadow:0 0 40px var(--emS);opacity:0}
.moon{width:80px;height:80px;color:var(--yl)}.moon svg{width:80px;height:80px}
.dk{left:1500px;top:640px;width:300px;height:220px;opacity:0;text-align:center}
.can{margin:0 auto;width:100px;height:150px;border-radius:16px;background:linear-gradient(90deg,#f59e0b,#fde047,#f59e0b);display:flex;align-items:center;justify-content:center}
.cnl{transform:rotate(-90deg);font-weight:900;color:#1c1405;font-size:24px;letter-spacing:.1em}
.dkt{font-size:30px;font-weight:900;margin-top:10px}
.dx{left:0;top:-40px;width:300px;height:300px;fill:none;stroke:var(--cr);stroke-width:16;stroke-linecap:round}
"""
    js = """
function seek(t){base(t);
  op($('br'),P(t,0,0.5)); tf($('br'),`translateX(${(1-P(t,0,0.6))*-60}px) rotateY(10deg)`);
  for(let k=0;$('ln'+k);k++)draw($('ln'+k),P(t,S.nodes+k*0.25,0.4,'inout'));
  for(let k=0;$('nd'+k);k++){const u=P(t,S.nodes+k*0.3,0.3,'back');op($('nd'+k),clamp((t-S.nodes-k*0.3)*5));
    $('nd'+k).setAttribute('r',8+5*u+2*Math.sin(t*4+k))}
  op($('bt'),P(t,0.2,0.5)); const u=P(t,S.charge0,Math.max(0.5,S.hours-S.charge0+0.6),'inout'); const v=lerp(S.frm,100,u);
  $('bf').style.width=v+'%'; $('bf').style.background=v<45?'var(--cr)':(v<80?'var(--gd)':'var(--em)');
  $('bf').style.boxShadow=v>=99?'0 0 50px var(--emS)':'none'; $('bp').textContent=Math.round(v)+'%'; op($('bb'),0.5+0.5*Math.sin(t*6));
  const h=P(t,S.hours,0.4,'back'); op($('hr'),clamp((t-S.hours)*5)); tf($('hr'),`scale(${lerp(0.6,1,h)})`);
  op($('dk'),P(t,S.drink-0.4,0.4)); draw($('dx1'),P(t,S.drink,0.25,'snap')); draw($('dx2'),P(t,S.drink+0.1,0.25,'snap'));
}
"""
    cues = [(s["nodes"] + k * 0.3, "pop") for k in range(0, 8, 2)] + [(hr, "chime_s"), (hr + 0.05, "check"), (dr, "stamp")]
    return body, css, js, s, dict(cam=dict(rx=[2, 1], ry=[3, -3], z=[0, 40])), cues


def t_survival_checklist(p, T, C, A):
    items = p.get("items") or [{"text": "Printed exam voucher + valid photo ID", "icon": "voucher"},
                               {"text": "Two sharpened HB / 2B pencils + clean eraser", "icon": "pencil"},
                               {"text": "A silent analog watch", "icon": "clock"},
                               {"text": "Phone alarms OFF · phone powered down in your bag", "icon": "power"},
                               {"text": "Light jacket + small snack or water", "icon": "jacket"}]
    n = len(items)
    locked = bool(p.get("locked"))
    per = (0.88 * T - 1.0) / max(1, n)
    at = [_cue(C, "i%d" % (k + 1), 1.0 + k * per, T, 0.6) for k in range(n)]
    s = dict(at=at, locked=locked)
    rows = "".join(H('<div class="cr2" id="r{{k}}"><div class="nb mono">{{n}}</div><div class="ci2" id="ci{{k}}">{{ic}}</div><div class="ct2" id="ct{{k}}">{{tx}}</div>'
                     '<div class="cbx" id="cb{{k}}"><div class="cmk" id="cm{{k}}">{{ck}}</div></div><div class="lk3">{{lk}}</div></div>', k=k, n=k + 1,
                     ic=icon(it.get("icon", "check")), tx=_esc(it.get("text", "")), ck=icon("check"), lk=icon("lock")) for k, it in enumerate(items))
    body = H("""<div class="ly"><div class="abs ckl glass" id="cl"><div class="hd2"><div><div class="kick">{{sub}}</div><div class="t2">{{title}}</div></div>
<div class="pc mono" id="pc">0/{{n}}</div></div><div class="pb2"><div class="pf2" id="pf"></div></div>{{rows}}</div>
<div class="abs unl mono" id="ul">{{ul}}</div></div>""", sub=_esc(p.get("sub", "PACK THE NIGHT BEFORE")), title=_esc(p.get("title", "EXAM-DAY SURVIVAL CHECKLIST")),
             n=n, rows=rows, ul=_esc(p.get("unlock", "🔒 UNLOCKS AT THE END OF THIS VIDEO")).replace("🔒", ""))
    css = """
.ckl{left:290px;top:84px;width:1340px;padding:26px 44px 22px}
.hd2{display:flex;justify-content:space-between;align-items:flex-end}.t2{font-size:52px;font-weight:900;margin-top:6px}
.pc{font-size:44px;font-weight:700;color:var(--em)}
.pb2{height:10px;border-radius:5px;background:rgba(148,163,184,.18);margin:18px 0 10px;overflow:hidden}.pf2{height:100%;width:0;background:linear-gradient(90deg,var(--em),var(--yl))}
.cr2{position:relative;display:flex;align-items:center;gap:24px;height:94px;padding:0 22px;border-radius:18px;margin-top:8px;border:2px solid transparent}
.nb{width:52px;height:52px;border-radius:50%;border:3px solid var(--dim);display:flex;align-items:center;justify-content:center;font-size:26px;font-weight:700;flex:none}
.ci2{width:70px;height:70px;flex:none;color:#cbd5e1}.ci2 svg{width:70px;height:70px;stroke-width:6}
.ct2{flex:1;font-size:38px;font-weight:700;white-space:nowrap}
.cbx{width:70px;height:70px;border-radius:16px;border:4px solid rgba(148,163,184,.45);position:relative;flex:none}
.cmk{position:absolute;left:-6px;top:-14px;width:84px;height:84px;color:var(--em);opacity:0;filter:drop-shadow(0 0 12px rgba(0,230,118,.7))}
.cmk svg{width:84px;height:84px;stroke-width:12}
.lk3{position:absolute;right:120px;top:22px;width:60px;height:60px;color:var(--gd);opacity:0}.lk3 svg{width:60px;height:60px}
.unl{left:0;right:0;top:800px;text-align:center;font-size:30px;letter-spacing:.24em;color:var(--gd);opacity:0}
"""
    js = """
function seek(t){base(t);
  const a=P(t,0,0.7,'out'); tf($('cl'),`translateY(${(1-a)*80}px) rotateX(${(1-a)*16+3}deg)`); op($('cl'),clamp(t*5));
  let done=0;
  S.at.forEach((t0,k)=>{const r=$('r'+k);const q=P(t,0.25+k*0.12,0.5);op(r,q);tf(r,`translateX(${(1-q)*-60}px)`);
    if(S.locked){$('ct'+k).style.filter='blur(9px)';op(r.querySelector('.lk3'),q*(0.6+0.4*Math.sin(t*3+k)));return}
    const act=t>=t0-0.6&&(k===S.at.length-1||t<S.at[k+1]-0.6);
    r.style.borderColor=act?'var(--emS)':'transparent'; r.style.background=act?'rgba(0,230,118,.07)':'transparent';
    const ic=$('ci'+k); ic.style.color=act||t>t0?'var(--em)':'#cbd5e1'; tf(ic,`scale(${1+0.12*(act?Math.abs(Math.sin((t-t0)*3)):0)})`);
    const u=P(t,t0,0.32,'back'),on=t>=t0; op($('cm'+k),on?1:0); tf($('cm'+k),`scale(${lerp(2.3,1,u)}) rotate(${(1-u)*-25}deg)`);
    $('cb'+k).style.borderColor=on?'var(--em)':'rgba(148,163,184,.45)'; if(on)done++});
  if(S.locked){const u=P(t,0.5,T-0.8,'inout');$('pf').style.width=(u*100)+'%';$('pc').textContent='??';op($('ul'),P(t,1.2,0.5)*(0.7+0.3*Math.sin(t*4)))}
  else{$('pc').textContent=done+'/'+S.at.length;$('pf').style.width=(done/S.at.length*100)+'%'}
}
"""
    cues = [(0.25 + k * 0.12, "pop") for k in range(n)] if locked else [(x, "check") for x in at] + [(x + 0.05, "stamp") for x in at]
    return body, css, js, s, dict(cam=dict(rx=[2, 1], ry=[-2, 2], z=[0, 40])), cues


def t_chapter_hit(p, T, C, A):
    num = str(p.get("number", 1))
    num = num.zfill(2) if num.isdigit() else num
    s = dict(hit=0.42, sweep=0.95, sub=1.15)
    body = H("""<div class="ly" style="transform:translateZ(-300px)"><div class="abs bign" id="bn">{{num}}</div><div class="abs jpw jp" id="jw">{{jp}}</div></div>
<div class="ly"><div class="abs cwh"><div class="kick" id="ck">{{kick}}</div><div class="tw2"><div class="ti2" id="ti">{{title}}</div><div class="sw3" id="sw">{{title}}</div></div>
<div class="rl" id="rl"></div><div class="sb mono" id="sb"></div></div><div class="abs sl2" id="sl"></div></div><div class="abs flash2" id="fl"></div>""",
             num=_esc(num), jp=_esc(p.get("jp", "")), kick=_esc(p.get("kicker", "PART " + num)), title=_esc(p.get("title", "")))
    css = """
.bign{right:40px;top:40px;font-size:760px;font-weight:900;line-height:1;color:transparent;-webkit-text-stroke:4px rgba(0,230,118,.22)}
.jpw{left:80px;top:120px;font-size:420px;font-weight:900;color:rgba(255,255,255,.035);line-height:1}
.cwh{left:150px;right:120px;top:300px}
.tw2{position:relative;margin-top:18px}
.ti2{font-size:138px;font-weight:900;line-height:1.04;letter-spacing:-.01em;text-transform:uppercase;white-space:nowrap;text-shadow:0 14px 60px rgba(0,0,0,.6)}
.sw3{position:absolute;inset:0;font-size:138px;font-weight:900;line-height:1.04;letter-spacing:-.01em;text-transform:uppercase;color:transparent;white-space:nowrap;
  background:linear-gradient(100deg,rgba(255,255,255,0) 40%,rgba(255,255,255,.95) 50%,rgba(255,255,255,0) 60%);background-size:300% 100%;-webkit-background-clip:text;background-clip:text}
.rl{height:8px;width:0;background:var(--em);margin:34px 0 24px;box-shadow:0 0 30px var(--em);border-radius:4px}
.sb{font-size:38px;font-weight:600;color:var(--dim);letter-spacing:.06em;min-height:50px}
.sl2{left:0;right:0;height:3px;top:0;background:linear-gradient(90deg,transparent,var(--em),transparent);opacity:.8}
.flash2{inset:0;background:var(--em);opacity:0;pointer-events:none}
"""
    js = """
function setup(){fit($('ti'),1650,60);$('sw').style.fontSize=$('ti').style.fontSize}
function seek(t){base(t);
  const m=P(t,S.hit-0.25,0.55,'snap'); const ti=$('ti');
  ti.style.clipPath=`inset(${(1-m)*100}% 0 0 0)`; tf(ti,`translateY(${(1-m)*90}px)`); mblur(ti,V(t,S.hit-0.25,0.55,'snap')*0.9);
  const g=t>S.hit&&t<S.hit+0.16?(1-(t-S.hit)/0.16):0; ti.style.textShadow=g>0?`${-14*g}px 0 rgba(239,68,68,.9),${14*g}px 0 rgba(0,230,118,.9)`:'0 14px 60px rgba(0,0,0,.6)';
  $('sw').style.clipPath=ti.style.clipPath; tf($('sw'),ti.style.transform); $('sw').style.backgroundPosition=`${lerp(130,-30,P(t,S.sweep,1.0,'inout'))}% 0`;
  op($('ck'),P(t,0.05,0.4)); $('ck').style.letterSpacing=lerp(0.8,0.3,P(t,0.05,1.0))+'em';
  $('rl').style.width=(P(t,S.hit,0.8,'out')*560)+'px'; typ($('sb'),D.sub,P(t,S.sub,0.9,'lin'));
  tf($('bn'),`translateX(${-60*t/T}px) scale(${1+0.05*t/T})`); op($('bn'),P(t,0,0.6)); op($('jw'),P(t,0.3,0.8));
  const sl=$('sl'); sl.style.top=((t*520)%1080)+'px';
  op($('fl'),t>=S.hit?Math.max(0,0.28*(1-(t-S.hit)/0.2)):0);
}
"""
    cues = [(max(0.0, s["hit"] - 0.35), "riser"), (s["hit"], "chapter"), (s["hit"] + 0.02, "bass_drop"), (s["sweep"], "whoosh")]
    return body, css, js, s, dict(sub=p.get("sub", ""), flow=120, cam=dict(rx=[4, 2], ry=[-3, 3], z=[0, 80])), cues


def _channel_card(A, W_, H_, cid="chn"):
    ch = A.get("channel") or {}
    if ch.get("url"):
        inner = '<img src="%s" style="width:100%%;height:100%%;display:block;border-radius:16px">' % ch["url"]
    else:                                                          # vector fallback card
        logo = ('<img src="%s">' % A["logo"]) if A.get("logo") else NINJA
        inner = H("""<div class="vc"><div class="vbn"><div class="vbt">{{nm}}</div><div class="vbs mono">{{sub}}</div></div>
<div class="vrow"><div class="vav">{{logo}}</div><div><div class="vnm">{{nm}}</div><div class="vhd">{{hd}}</div><div class="vds">Daily JLPT listening · N5–N1</div>
<div class="vsb">Subscribe</div></div></div></div>""", nm=_esc(A.get("name", "")), sub=_esc(A.get("url", "")), logo=logo, hd=_esc(A.get("handle", "")))
    return '<div class="chf" id="%s" style="width:%dpx;height:%dpx">%s</div>' % (cid, W_ + 28, H_ + 28, '<div class="chi">%s</div>' % inner)


CHANNEL_CSS = """
.chf{padding:14px;border-radius:28px;background:linear-gradient(150deg,#0f172a,#0b1220);border:2px solid rgba(0,230,118,.55);
  box-shadow:0 0 0 1px rgba(255,255,255,.06),0 0 60px rgba(0,230,118,.28),0 60px 120px rgba(0,0,0,.7)}
.chi{position:relative;width:100%;height:100%;border-radius:16px;overflow:hidden;background:#0f0f0f}
.vc{position:absolute;inset:0;background:#0f0f0f;color:#f1f1f1}
.vbn{position:absolute;left:4%;right:4%;top:4%;height:44%;border-radius:18px;background:linear-gradient(120deg,#00c853,#0b3d2a 60%,#0b1220);display:flex;flex-direction:column;
  justify-content:center;padding-left:6%}
.vbt{font-size:64px;font-weight:900}.vbs{font-size:24px;opacity:.8;margin-top:8px}
.vrow{position:absolute;left:4%;right:4%;top:54%;display:flex;gap:4%;align-items:flex-start}
.vav{width:150px;height:150px;border-radius:50%;overflow:hidden;flex:none}.vav img{width:100%;height:100%;object-fit:cover}
.vnm{font-size:44px;font-weight:900}.vhd{font-size:24px;color:#aaa;margin-top:6px}.vds{font-size:22px;color:#aaa;margin-top:4px}
.vsb{display:inline-block;margin-top:14px;padding:10px 24px;border-radius:999px;background:#f1f1f1;color:#0f0f0f;font-weight:700;font-size:26px}
"""


def t_subscribe_outro(p, T, C, A):
    ch = A.get("channel") or {}
    iw, ih = ch.get("w", 1920), ch.get("h", 950)
    W_ = 1000
    H_ = int(round(W_ * ih / float(iw)))
    if H_ > 560:
        H_ = 560
        W_ = int(round(H_ * iw / float(ih)))
    btn = ch.get("btn") or [0.23, 0.80, 0.10, 0.06]
    fx, fy = 100, max(150, 450 - (H_ + 28) // 2)
    bx, by = 14 + btn[0] * W_, 14 + btn[1] * H_                       # card-local px (frame padding 14)
    bw, bh = max(70.0, btn[2] * W_), max(30.0, btn[3] * H_)
    mock = _cue(C, "mock", 0.3, T, 0.2)
    sub = _cue(C, "sub", 0.38 * T, T, mock + 2.0)
    com = _cue(C, "comment", max(sub + 3.0, 0.6 * T), T, sub + 1.0)
    gk = _cue(C, "goukaku", max(com + 1.5, 0.72 * T), T, com + 0.5)
    fin = _cue(C, "final", max(gk + 2.0, 0.86 * T), T, gk + 0.8)
    s = dict(mock=mock, sub=sub, com=com, gk=gk, fin=fin, bx=bx, by=by, glide=max(mock + 0.5, sub - 1.1))
    lv = A.get("levels") or ["N5", "N4", "N3", "N2", "N1"]
    chips = "".join('<span class="lc" id="lc%d">%s</span>' % (k, _esc(x)) for k, x in enumerate(lv))
    poll = "".join('<span class="pl2" id="po%d">%s</span>' % (k, _esc(x)) for k, x in enumerate(lv))
    logo = ('<img src="%s">' % A["logo"]) if A.get("logo") else NINJA
    card = _channel_card(A, W_, H_)
    inside = H("""<div class="subd" id="sbd" style="left:{{sx}}px;top:{{sy}}px;height:{{sh}}px;font-size:{{fs}}px"><span class="sck">{{ck}}</span><span>Subscribed</span>
<span class="sbl" id="bl">{{bell}}</span></div><div class="ring" id="rp1" style="left:{{bx}}px;top:{{by}}px;border-color:var(--em)"></div>
<div class="ring" id="rp2" style="left:{{bx}}px;top:{{by}}px;border-color:#fff"></div>
<svg class="cur" id="cu" viewBox="0 0 64 64"><path d="M6 4 L6 50 L18 39 L27 58 L35 54 L26 36 L42 36 Z" fill="#fff" stroke="#0b1220" stroke-width="3" stroke-linejoin="round"/></svg>""",
               sx=int(bx - bw * 0.62), sy=int(by - bh * 0.55), sh=int(bh * 1.1), fs=max(16, int(bh * 0.5)), ck=icon("check"), bell=icon("bell"),
               bx=int(bx), by=int(by))
    card = card[:-6] + inside + "</div>"                            # inside the frame: transforms with the card
    body = H("""<div class="ly"><div class="abs cwrap" id="cw" style="left:{{fx}}px;top:{{fy}}px">{{card}}
<div class="chl" id="chl"><span class="kick hdl">{{hd}}</span><span class="chn2">{{nm}}</span></div></div>
<div class="abs mk2 glass" id="mk"><div class="kick" style="color:var(--yl)">{{mk_k}}</div><div class="mt2">{{mk_t}}</div>
<div class="url mono" id="ur"><span id="urt"></span><i class="car" id="car"></i></div><div class="lcs">{{chips}}</div>
<div class="cta" id="cta">{{cta}} ▶</div><div class="dsc mono">{{dsc}}</div></div>
<div class="abs gk glass" id="gk"><div class="kick">{{gk_k}}</div><div class="gkw">“{{word}}”</div><div class="gkj"><span class="jp">合格</span> = PASS</div>
<div class="gki" id="gi">{{tgt}}</div><div class="polls">{{poll}}</div></div></div>
<div class="abs scrim" id="sc"></div><div class="abs fin" id="fn"><div class="flg">{{logo}}</div><div class="fj2 jp">頑張ってください！</div><div class="fe2">{{fin}}</div></div>""",
             card=card, fx=fx, fy=fy, hd=_esc(A.get("handle", "")), nm=_esc(A.get("name", "")),
             mk_k=_esc(p.get("mock_kicker", "FREE · N5 → N1")), mk_t=_esc(p.get("mock_title", "JLPT MOCK TESTS")), chips=chips,
             cta=_esc(p.get("cta", "TAKE A FREE TEST")), dsc=_esc(p.get("desc", "LINK IN THE DESCRIPTION ↓")),
             gk_k=_esc(p.get("comment_kicker", "COMMENT BELOW")), word=_esc(A.get("comment", "GOUKAKU")), tgt=icon("target"), poll=poll, logo=logo,
             fin=_esc(p.get("final", "GANBATTE KUDASAI — YOU'VE GOT THIS!")))
    css = CHANNEL_CSS + """
.cwrap{transform-style:preserve-3d}.chf{position:relative}
.subd{position:absolute;display:flex;align-items:center;gap:.45em;padding:0 .9em;border-radius:999px;background:#272727;color:#f1f1f1;font-weight:700;white-space:nowrap;
  box-shadow:0 0 0 2px var(--em),0 0 30px var(--emS);opacity:0;transform-origin:35% 50%;z-index:5}
.sck{width:1.1em;height:1.1em;color:var(--em)}.sck svg{width:1.1em;height:1.1em;stroke-width:12}
.sbl{width:1.15em;height:1.15em;color:var(--yl);transform-origin:50% 10%}.sbl svg{width:1.15em;height:1.15em;stroke-width:8}
.chf .ring{z-index:6}
.cur{position:absolute;left:0;top:0;width:60px;height:60px;filter:drop-shadow(0 6px 10px rgba(0,0,0,.6));opacity:0;z-index:7}
.chl{margin-top:20px;display:flex;gap:22px;align-items:baseline}.hdl{text-transform:none;letter-spacing:.08em}.chn2{font-size:30px;font-weight:800}
.mk2{left:1250px;top:130px;width:570px;padding:28px 34px}
.mt2{font-size:48px;font-weight:900;margin-top:6px;white-space:nowrap}
.url{margin-top:16px;font-size:28px;font-weight:700;padding:14px 18px;border-radius:14px;background:rgba(0,0,0,.45);border:2px solid var(--emS);color:var(--em);
  white-space:nowrap;overflow:hidden}
.car{display:inline-block;width:12px;height:30px;background:var(--em);vertical-align:-5px;margin-left:4px}
.lcs{display:flex;gap:10px;margin-top:18px}.lc{padding:7px 16px;border-radius:12px;border:2px solid rgba(148,163,184,.35);font-size:28px;font-weight:900}
.cta{margin-top:20px;display:inline-block;padding:14px 28px;border-radius:16px;background:var(--em);color:#04210f;font-size:32px;font-weight:900;box-shadow:0 0 40px var(--emS)}
.dsc{font-size:19px;letter-spacing:.16em;color:var(--dim);margin-top:14px}
.gk{left:1250px;top:560px;width:570px;padding:24px 34px 22px;border-color:rgba(245,158,11,.5)}
.gkw{font-size:58px;font-weight:900;color:var(--gd);text-shadow:0 0 40px rgba(245,158,11,.45);line-height:1.12;margin-top:4px;white-space:nowrap}
.gkj{font-size:28px;font-weight:800;color:var(--dim)}.gkj .jp{color:var(--yl);font-size:34px}
.gki{position:absolute;right:28px;top:26px;width:104px;height:104px;color:var(--gd)}.gki svg{width:104px;height:104px;stroke-width:6}
.polls{display:flex;gap:10px;margin-top:14px}.pl2{padding:5px 15px;border-radius:10px;background:rgba(255,255,255,.06);font-size:25px;font-weight:900;color:var(--dim)}
.scrim{inset:0;background:radial-gradient(ellipse at 50% 45%,rgba(7,11,20,.80),rgba(7,11,20,.94));opacity:0}
.fin{left:0;right:0;top:230px;text-align:center;opacity:0}
.flg{width:150px;height:150px;margin:0 auto 20px;border-radius:50%;overflow:hidden;box-shadow:0 0 0 5px var(--emS)}.flg img{width:100%;height:100%;object-fit:cover}
.fj2{font-size:124px;font-weight:900;color:var(--tx);text-shadow:0 0 60px var(--emS)}
.fe2{font-size:52px;font-weight:900;color:var(--em);margin-top:14px;letter-spacing:.04em}
"""
    js = """
function camX(t){const f1=P(t,0,0.9,'out'),f2=P(t,S.glide-0.6,1.0,'inout'),f3=P(t,S.com-0.3,1.0,'inout'),f4=P(t,S.fin-0.4,1.2,'inout');
  let x=lerp(-30,-50,f1),z=lerp(-60,0,f1),ry=-3;
  x=lerp(x,50,f2);z=lerp(z,30,f2);ry=lerp(ry,3,f2);
  x=lerp(x,-50,f3);z=lerp(z,20,f3);ry=lerp(ry,-3,f3);
  x=lerp(x,0,f4);z=lerp(z,-60,f4);ry=lerp(ry,0,f4);
  return `translate3d(${x}px,0px,${z}px) rotateY(${ry+0.8*Math.sin(t*0.4)}deg) rotateX(${0.6*Math.sin(t*0.5)}deg)`}
function seek(t){base(t);
  const a=P(t,0,0.8,'out'); tf($('cw'),`rotateY(${lerp(20,7,a)}deg) rotateX(2deg) translateY(${(1-a)*60}px)`); op($('cw'),clamp(t*4));
  op($('chl'),P(t,0.5,0.6)); const m=P(t,S.mock,0.6,'out'); op($('mk'),m); tf($('mk'),`translateX(${(1-m)*120}px) rotateY(-7deg)`);
  typ($('urt'),D.url,P(t,S.mock+0.4,1.4,'lin')); op($('car'),Math.floor(t*3)%2?1:0.15);
  for(let k=0;$('lc'+k);k++){const on=t>S.mock+1.9+k*0.25;const e=$('lc'+k);e.style.borderColor=on?'var(--em)':'rgba(148,163,184,.35)';e.style.color=on?'var(--em)':'var(--tx)';
    e.style.boxShadow=on?'0 0 20px var(--emS)':'none'}
  const pc=0.5+0.5*Math.sin(t*4); $('cta').style.boxShadow=`0 0 ${30+30*pc}px var(--emS)`;
  const gk=P(t,0.9,0.6); const pu=t>S.gk?Math.abs(Math.sin((t-S.gk)*4)):0; op($('gk'),gk);
  tf($('gk'),`translateX(${(1-gk)*120}px) rotateY(-7deg) scale(${1+0.04*pu})`); $('gk').style.boxShadow=pu?`0 0 ${50*pu}px rgba(245,158,11,.35),0 40px 90px rgba(0,0,0,.55)`:'';
  tf($('gi'),`rotate(${t*40}deg) scale(${1+0.14*pu})`);
  for(let k=0;$('po'+k);k++){const on=t>S.com&&Math.floor((t-S.com)*3)%5===k;const e=$('po'+k);e.style.background=on?'var(--gd)':'rgba(255,255,255,.06)';e.style.color=on?'#1c1405':'var(--dim)'}
  const cu=$('cu'); const g=P(t,S.glide,S.sub-S.glide,'inout'); const x0=S.bx+520,y0=S.by+330;
  const cx=lerp(lerp(x0,S.bx+200,g),lerp(S.bx+200,S.bx,g),g), cy=lerp(lerp(y0,S.by+140,g),lerp(S.by+140,S.by,g),g);
  const dip=t>S.sub&&t<S.sub+0.16?0.82:1; op(cu,t>S.glide-0.2&&t<S.sub+2.2?clamp((t-S.glide+0.2)*5)*(1-P(t,S.sub+1.6,0.6)):0);
  tf(cu,`translate(${cx-6}px,${cy-4}px) scale(${dip})`);
  wave($('rp1'),t,S.sub,0,1.6); wave($('rp2'),t,S.sub+0.08,0,1.2);
  const sb=P(t,S.sub+0.08,0.35,'back'); op($('sbd'),t>S.sub+0.08?1:0); tf($('sbd'),`scale(${lerp(0.6,1,sb)})`);
  const bt=t-S.sub-0.35; tf($('bl'),`rotate(${bt>0?Math.sin(bt*28)*26*Math.exp(-bt*2.2):0}deg)`);
  const f=P(t,S.fin,0.8,'inout'); op($('sc'),f); op($('fn'),P(t,S.fin+0.2,0.7)); tf($('fn'),`translateY(${(1-P(t,S.fin+0.2,0.8))*40}px) scale(${0.94+0.06*f})`);
}
"""
    cues = [(0.1, "whoosh"), (mock + 0.4, "type"), (s["glide"], "whoosh_s"), (sub, "mouse_click"), (sub + 0.35, "bell_chime"),
            (com, "pop"), (gk, "chime_s"), (fin, "riser"), (fin + 0.9, "reveal")]
    return body, css, js, s, dict(url=A.get("url", ""), cam=None), cues


def t_title_sting(p, T, C, A):
    """Cold-open end card: black dead-silence beat (p.silence s) -> white flash + title slam (sub-bass drop)."""
    sil = float(p.get("silence", 0.2))
    s = dict(hit=sil)
    body = H("""<div class="ly"><div class="abs stw"><div class="kick" id="sk">{{kick}}</div><div class="stt" id="st">{{title}}</div>
<div class="stb" id="sb"></div><div class="sts" id="ss">{{sub}}</div></div></div>
<div class="abs blk" id="bk"></div><div class="abs fl3" id="fl"></div>""", kick=_esc(p.get("kicker", "")), title=_esc(p.get("title", "")),
             sub=_esc(p.get("sub", "")))
    css = """
.stw{left:0;right:0;top:330px;text-align:center}
.stt{font-size:170px;font-weight:900;line-height:1;letter-spacing:-.01em;white-space:nowrap;margin-top:18px;text-transform:uppercase}
.stb{height:10px;width:0;margin:34px auto 26px;background:var(--em);box-shadow:0 0 40px var(--em);border-radius:5px}
.sts{font-size:42px;font-weight:800;color:var(--dim);letter-spacing:.08em;text-transform:uppercase}
.blk{inset:0;background:#000}.fl3{inset:0;background:#fff;opacity:0}
"""
    js = """
function setup(){fit($('st'),1760,70)}
function seek(t){base(t);
  const on=t>=S.hit; op($('bk'),on?0:1); op($('fl'),on?Math.max(0,1-(t-S.hit)/0.22):0);
  const u=P(t,S.hit,0.32,'snap'); tf($('st'),`scale(${lerp(1.3,1,u)})`); mblur($('st'),on?V(t,S.hit,0.32,'snap')*0.6:0);
  const g=on&&t<S.hit+0.18?(1-(t-S.hit)/0.18):0;
  $('st').style.textShadow=g>0?`${-16*g}px 0 rgba(239,68,68,.9),${16*g}px 0 rgba(0,230,118,.9)`:'0 0 60px rgba(0,230,118,.35)';
  op($('sk'),P(t,S.hit+0.1,0.3)); $('sb').style.width=(P(t,S.hit+0.05,0.45,'out')*620)+'px'; op($('ss'),P(t,S.hit+0.25,0.35));
}
"""
    return body, css, js, s, dict(cam=dict(z=[0, 50], sway=0.3)), [(sil, "hit")]


TEMPLATES = dict(kinetic_text=t_kinetic_text, marks_spike=t_marks_spike, jlpt_ladder=t_jlpt_ladder, red_card_hazard=t_red_card_hazard,
                 phone_alarm=t_phone_alarm, power_off_toggle=t_power_off_toggle, watch_compare=t_watch_compare, exam_desk=t_exam_desk,
                 dokkai_scanner=t_dokkai_scanner, dokkai_shikashi_highlight=t_dokkai_shikashi_highlight,
                 dokkai_tsumari_funnel=t_dokkai_tsumari_funnel, dokkai_wakedewanai_flip=t_dokkai_wakedewanai_flip, quiz_hud=t_quiz_hud,
                 quiz_countdown=t_quiz_countdown, audio_once=t_audio_once, choice_scan=t_choice_scan, shorthand_notepad=t_shorthand_notepad,
                 three_second_rule=t_three_second_rule, panic_domino=t_panic_domino, omr_sheet=t_omr_sheet, countdown_72h=t_countdown_72h,
                 sleep_battery=t_sleep_battery, survival_checklist=t_survival_checklist, chapter_hit=t_chapter_hit,
                 subscribe_outro=t_subscribe_outro, title_sting=t_title_sting)
TYPES = tuple(TEMPLATES)
FLOOR = ("title_sting", "kinetic_text", "jlpt_ladder", "red_card_hazard", "quiz_countdown", "three_second_rule", "chapter_hit", "marks_spike",
         "watch_compare", "sleep_battery", "countdown_72h", "subscribe_outro", "audio_once")
MAXLEN = dict(kinetic_text=6.0, marks_spike=8.0, chapter_hit=7.0, subscribe_outro=45.0, survival_checklist=30.0)
REQUIRED = {"kinetic_text": ("lines", "p.lines [1-3 short lines]")}


# ====================================================================== brand assets (outro / pop-up)
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")


def find_brand(work, brand=None):
    """(logo path | None, channel screenshot path | None) in the media folder."""
    brand = brand or {}
    if not work or not os.path.isdir(work):
        return None, None
    files = sorted(f for f in os.listdir(work) if f.lower().endswith(IMG_EXT) and os.path.isfile(os.path.join(work, f)))
    want = brand.get("logo") or "logo.png"
    logo = os.path.join(work, want) if os.path.exists(os.path.join(work, want)) else \
        next((os.path.join(work, f) for f in files if f.lower().startswith("logo")), None)
    want = brand.get("channel") or "channel_subscribe.png"
    if os.path.exists(os.path.join(work, want)):
        return logo, os.path.join(work, want)
    skip = re.compile(r"^(logo|studio_bg|preview_sheet|thumb|thumbnail|cover)|_final|_preview", re.I)
    cands = [f for f in files if not skip.search(f) and os.path.join(work, f) != logo]
    if not cands:
        return logo, None
    pref = [f for f in cands if re.search(r"screenshot|screen shot|image|channel|subscribe|youtube", f, re.I)] or cands

    def area(f):
        try:
            from PIL import Image
            with Image.open(os.path.join(work, f)) as im:
                return im.size[0] * im.size[1]
        except Exception:                                          # noqa: BLE001
            return 0
    return logo, os.path.join(work, max(pref, key=area))


def detect_crop_top(img, lo=0.05, hi=0.22, fallback=0.115):
    """Fraction of the height to cut off the top: the browser / YouTube header (search bar, + Create,
    bell).  Header rows are mostly the page background colour; the banner rows are not."""
    import numpy as np
    h, w = img.shape[:2]
    bg = np.median(img[:max(2, int(0.025 * h))].reshape(-1, 3), axis=0)
    close = (np.abs(img.astype(np.int16) - bg.astype(np.int16)).max(axis=2) < 16).mean(axis=1)
    y0, y1 = int(lo * h), int(hi * h)
    for y in range(y0, y1):
        if close[y] < 0.6 and close[y:y + 6].max() < 0.6:
            cut = max(int(lo * h), y - int(0.012 * h))
            return cut / float(h), True
    return fallback, False


def detect_button(img, default=(0.23, 0.80, 0.10, 0.06)):
    """Subscribe button (white pill on dark mode, black pill on light) in the lower part of the
    cropped card -> (cx, cy, w, h) fractions, or the default near x 23 %, y 80 %."""
    import cv2
    import numpy as np
    h, w = img.shape[:2]
    ya, xb = int(0.50 * h), int(0.75 * w)
    roi = img[ya:, :xb]
    best = None
    for mask in ((roi.min(axis=2) > 222), (roi.max(axis=2) < 40)):
        m = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
        n, _lab, st, _c = cv2.connectedComponentsWithStats(m, 8)
        for k in range(1, n):
            x, y, bw, bh, area = st[k]
            if not (0.022 * h <= bh <= 0.14 * h and 1.8 <= bw / max(1, bh) <= 6.5 and area >= 0.72 * bw * bh):
                continue
            cx, cy = (x + bw / 2) / w, (ya + y + bh / 2) / h
            d = abs(cx - default[0]) + abs(cy - default[1])
            if best is None or d < best[0]:
                best = (d, (cx, cy, bw / float(w), bh / float(h)))
    return (list(best[1]), True) if best and best[0] < 0.6 else (list(default), False)


def prepare_channel(path, cache_dir, crop_top="auto", button="auto", log=print):
    """Channel screenshot -> cached cropped PNG + Subscribe-button box.  -> dict(path, w, h, btn, crop)."""
    import cv2
    sig = PL.key_of(VERSION, "chan", PL.file_sig(path), crop_top, button)
    d = os.path.join(cache_dir, "brand")
    meta = os.path.join(d, "chan_%s.json" % sig)
    if os.path.exists(meta):
        m = json.load(open(meta))
        if os.path.exists(m.get("path", "")):
            return m
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return None
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if crop_top == "auto":
        ct, found = detect_crop_top(rgb)
    else:
        ct, found = float(crop_top), True
    y = int(round(ct * rgb.shape[0]))
    out = rgb[y:]
    if button == "auto":
        btn, bfound = detect_button(out)
    else:
        btn, bfound = (list(button) + [0.10, 0.06])[:4], True
    os.makedirs(d, exist_ok=True)
    png = os.path.join(d, "chan_%s.png" % sig)
    cv2.imwrite(png, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    m = dict(path=png, w=int(out.shape[1]), h=int(out.shape[0]), btn=[round(float(v), 4) for v in btn], crop=round(ct, 4),
             crop_auto=found, btn_auto=bfound, src=os.path.basename(path))
    json.dump(m, open(meta, "w"), indent=1)
    log("  channel card %s: top %.1f %% cropped (%s), Subscribe button at x %.0f %% y %.0f %% (%s)" % (
        os.path.basename(path), ct * 100, "detected" if found else "default", btn[0] * 100, btn[1] * 100,
        "detected" if bfound else "default"))
    return m


def assets(work, cache_dir, brand=None, log=print):
    """Brand assets for the pages: {logo, channel{url,w,h,btn}, name, handle, url, comment, ...} + file sigs."""
    brand = dict(brand or {})
    logo, chan = find_brand(work, brand)
    out = dict(name=brand.get("name", ""), handle=brand.get("handle", ""), url=brand.get("url", ""), comment=brand.get("comment", "GOUKAKU"),
               levels=brand.get("levels"), logo="", channel=None, sig=[])
    if logo:
        out["logo"] = "file://" + os.path.abspath(logo)
        out["sig"].append(PL.file_sig(logo))
    if chan:
        try:
            m = prepare_channel(chan, cache_dir, brand.get("crop_top", "auto"), brand.get("button", "auto"), log=log)
        except Exception as e:                                     # noqa: BLE001
            log("  channel screenshot %s unusable (%s) -> vector card" % (os.path.basename(chan), e))
            m = None
        if m:
            out["channel"] = dict(url="file://" + os.path.abspath(m["path"]), w=m["w"], h=m["h"], btn=m["btn"])
            out["sig"].append(PL.file_sig(chan))
            out["sig"].append(m["btn"])
    return out


# ====================================================================== build / render
def _hud_l(scene, A):
    p = scene.get("p", {})
    return _esc(p.get("hud") or ("%s // %s" % ((A.get("name") or "FIELD FILE").split("—")[0].strip().upper(),
                                               scene["type"].replace("_", " ").upper())))


def build_html(scene, theme, A, out_html):
    ty = scene["type"]
    p = scene.get("p", {})
    T = float(scene["dur"])
    C = {k: float(v) for k, v in (scene.get("cues") or {}).items()}
    body, css, js, sched, data, cues = TEMPLATES[ty](p, T, C, A)
    d = dict(p=p, s=sched, T=T, C=C, A={k: v for k, v in A.items() if k != "sig"}, flow=40, hudr=p.get("hud_r", "REC"))
    d.update({k: v for k, v in data.items()})
    if d.get("cam") is None:
        d.pop("cam", None)
    floor = '<div id="floor"></div><div id="horizon"></div>' if p.get("floor", ty in FLOOR) else ""
    html = (BASE.replace("__GF__", PL.google_fonts_css()).replace("__FACES__", PL.font_faces_css()).replace("__FONT__", PL.FONT_STACK)
            .replace("__VARS__", palette(theme)).replace("__BODYBG__", "var(--bg)").replace("__FLOOR__", floor)
            .replace("__CSS__", css).replace("__BODY__", body).replace("__JS__", js)
            .replace("__HUDL__", _hud_l(scene, A)).replace("__HUDB__", _esc(p.get("hud_b", "JLPT // 日本語能力試験")))
            .replace("__DATA__", json.dumps(d, ensure_ascii=False)).replace("__NOISE__", noise_uri()))
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    open(out_html, "w", encoding="utf-8").write(html)
    return cues


def cues(scene, A=None):
    """Semantic / concrete SFX cues (local s) on the same schedule the page animates with."""
    try:
        C = {k: float(v) for k, v in (scene.get("cues") or {}).items()}
        r = TEMPLATES[scene["type"]](scene.get("p", {}), float(scene["dur"]), C, A or {})
    except Exception:                                              # noqa: BLE001
        return []
    return [(t, k) for t, k in r[5] if 0 <= t < scene["dur"]]


_SRC = {}


def code_key(ty):
    """Hash of the page code a scene type uses (template + shared stage): edited templates re-render."""
    if ty not in _SRC:
        import hashlib
        import inspect
        src = inspect.getsource(TEMPLATES[ty]) + BASE + WCARD_CSS + WCARD_JS + PROWS_CSS + CHANNEL_CSS + json.dumps(ICONS, sort_keys=True)
        _SRC[ty] = hashlib.sha1(src.encode("utf-8")).hexdigest()[:10]
    return _SRC[ty]


def spec(scene, theme, A=None):
    A = A or {}
    return dict(v=VERSION, code=code_key(scene["type"]), type=scene["type"], p=scene.get("p", {}), dur=round(scene["dur"], 3), theme=theme,
                C={k: round(float(v), 2) for k, v in (scene.get("cues") or {}).items()},
                A=[A.get("sig"), A.get("name"), A.get("handle"), A.get("url"), A.get("comment"), A.get("levels")]
                if scene["type"] == "subscribe_outro" or scene["type"] == "jlpt_ladder" else None,
                stack=PL.FONT_STACK[:40])


def render_plate(scene, theme, A, out_mp4, key, ow, oh, cache_dir, times=None, log=print):
    """Page -> plate (every frame unless `times`).  Returns ("svg", path) or raises."""
    n = max(1, int(round(scene["dur"] * PL.FPS)))
    times = [k / PL.FPS for k in range(n)] if times is None else times
    html = os.path.join(cache_dir, "html", "%s_%s.html" % (scene["type"], key))
    build_html(scene, theme, A or {}, html)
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
    log("    svg %-24s %d frames, %.0fs%s" % (scene["type"], len(times), time.time() - t0, ("  JS: " + errs[0][:160]) if errs else ""))
    if errs:
        raise RuntimeError("page script error in %s: %s" % (scene["type"], errs[0][:200]))
    return "svg", out_mp4


def fallback_scene(scene):
    """v1 doc_kit card with the scene's words (no Chromium here)."""
    p = scene.get("p", {})
    lines = [x for x in [p.get("kicker"), p.get("title")] + list(p.get("lines") or []) if x][:3] or \
        [scene["type"].replace("_", " ").upper()]
    return dict(scene, type="statement", p=dict(lines=[str(x) for x in lines], size=84))


# ====================================================================== overlays (RGBA, composited by the engine)
POPUP_CSS = """
.pop{position:absolute;left:10px;top:10px;width:860px;height:150px;border-radius:80px;display:flex;align-items:center;gap:22px;padding:0 26px 0 18px;
  background:linear-gradient(120deg,rgba(11,18,34,.92),rgba(15,23,42,.86));border:2px solid rgba(0,230,118,.6);
  box-shadow:0 0 40px rgba(0,230,118,.25),0 20px 50px rgba(0,0,0,.5);color:#f1f5f9}
.plg{width:112px;height:112px;border-radius:50%;overflow:hidden;flex:none;box-shadow:0 0 0 4px rgba(0,230,118,.35)}.plg img{width:100%;height:100%;object-fit:cover}
.ptx{flex:1;min-width:0;overflow:hidden}.pnm{font-size:27px;font-weight:900;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.phd{font:600 20px 'JetBrains Mono',monospace;color:#94a3b8;margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pbt{position:relative;flex:none;padding:14px 24px;border-radius:999px;background:#f1f1f1;color:#0f0f0f;font-size:26px;font-weight:800;display:flex;align-items:center;gap:10px}
.pbt.on{background:#272727;color:#f1f1f1;box-shadow:0 0 0 2px #00E676,0 0 24px rgba(0,230,118,.5)}
.pbl{width:30px;height:30px;color:#FFD400;transform-origin:50% 10%}.pbl svg{width:30px;height:30px;stroke-width:9}
.pck{width:26px;height:26px;color:#00E676}.pck svg{width:26px;height:26px;stroke-width:12}
.pcu{position:absolute;left:0;top:0;width:46px;height:46px;filter:drop-shadow(0 4px 6px rgba(0,0,0,.6))}
.prp{position:absolute;width:60px;height:60px;border-radius:50%;border:4px solid #00E676;opacity:0}
"""
POPUP_JS = """
function seek(t){const c=$('pp');const a=P(t,0,0.45,'back'),x=P(t,T-0.4,0.4,'in');
  c.style.opacity=clamp(t*6)*(1-x); c.style.transform=`translateX(${(1-a)*-300-x*200}px)`;
  const click=D.click; const b=$('pb'); const on=t>=click+0.05; b.className='pbt'+(on?' on':'');
  $('pbx').innerHTML=on?D.on:'Subscribe'; const bl=$('pbl'); bl.style.display=on?'inline-block':'none';
  const bt=t-click-0.25; bl.style.transform=`rotate(${bt>0?Math.sin(bt*28)*28*Math.exp(-bt*2.4):0}deg)`;
  const r=b.getBoundingClientRect(); const bx=r.left+r.width*0.5, by=r.top+r.height*0.55;
  const g=P(t,0.35,click-0.35,'inout'); const cu=$('cu'); cu.style.opacity=t<click+0.9?clamp((t-0.3)*5)*(1-P(t,click+0.5,0.4)):0;
  cu.style.transform=`translate(${lerp(bx+160,bx,g)}px,${lerp(by+90,by,g)}px) scale(${t>click&&t<click+0.14?0.82:1})`;
  const rp=$('rp'); const u=clamp((t-click)/0.6); rp.style.left=(bx-30)+'px'; rp.style.top=(by-30)+'px';
  rp.style.opacity=t>click?(1-u):0; rp.style.transform=`scale(${0.4+u*2.2})`}
"""


def popup_html(ov, A, out_html):
    dur = float(ov["t1"] - ov["t0"])
    logo = ('<img src="%s">' % A["logo"]) if A.get("logo") else NINJA
    body = H("""<div class="pop" id="pp"><div class="plg">{{logo}}</div><div class="ptx"><div class="pnm">{{nm}}</div><div class="phd">{{hd}}</div></div>
<div class="pbt" id="pb"><span id="pbx">Subscribe</span><span class="pbl" id="pbl">{{bell}}</span></div></div>
<div class="prp" id="rp"></div><svg class="pcu" id="cu" viewBox="0 0 64 64"><path d="M6 4 L6 50 L18 39 L27 58 L35 54 L26 36 L42 36 Z" fill="#fff" stroke="#0b1220" stroke-width="3"/></svg>""",
             logo=logo, nm=_esc(A.get("name", "")), hd=_esc(A.get("handle", "")), bell=icon("bell"))
    on = '<span class="pck">%s</span>Subscribed' % icon("check")
    d = dict(p=ov.get("p", {}), s={}, T=dur, C={}, A={}, click=min(dur - 1.0, float(ov.get("p", {}).get("click", 1.25))), on=on)
    html = (BASE.replace("__GF__", PL.google_fonts_css()).replace("__FACES__", PL.font_faces_css()).replace("__FONT__", PL.FONT_STACK)
            .replace("__VARS__", palette({})).replace("__BODYBG__", "transparent").replace("__FLOOR__", "").replace("__CSS__", POPUP_CSS +
            "#glow0,#world,#hud,.scan,#grain,.vig{display:none}").replace("__BODY__", "").replace("__JS__", POPUP_JS)
            .replace("__HUDL__", "").replace("__HUDB__", "").replace("__DATA__", json.dumps(d, ensure_ascii=False)).replace("__NOISE__", noise_uri()))
    html = html.replace('<div class="scan"></div>', body + '<div class="scan"></div>')
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    open(out_html, "w", encoding="utf-8").write(html)
    return d["click"]


POP_W, POP_H = 900, 200                                            # design px of the capture box


def overlay_frames(ov, A, cache_dir, scale, log=print):
    """Every frame of a pop-up overlay as RGBA PNGs (cached).  -> (dir, meta) or None (no browser)."""
    import cv2
    dur = ov["t1"] - ov["t0"]
    key = PL.key_of(VERSION, "popup", ov.get("p", {}), round(dur, 2), scale, A.get("sig"), A.get("name"), A.get("handle"))
    d = os.path.join(cache_dir, "plates", "overlay_%s" % key)
    meta = os.path.join(d, "meta.json")
    if os.path.exists(meta):
        return d, json.load(open(meta))
    if not PL.have_browser():
        return None
    html = os.path.join(cache_dir, "plates", "html", "popup_%s.html" % key)
    click = popup_html(ov, A, html)
    n = max(1, int(round(dur * PL.FPS)))
    os.makedirs(d, exist_ok=True)
    pg = PL.Page(scale=scale, transparent=True)
    try:
        pg.open(html, ready_timeout=30)
        for k in range(n):
            pg.seek(k / PL.FPS, 3000)
            im = pg.shot(clip=(0, 0, POP_W, POP_H), alpha=True)
            cv2.imwrite(os.path.join(d, "%03d.png" % k), cv2.cvtColor(im, cv2.COLOR_RGBA2BGRA))
    finally:
        pg.close()
    m = dict(n=n, w=POP_W, h=POP_H, click=click)
    json.dump(m, open(meta, "w"))
    log("    overlay subscribe_popup %d frames" % n)
    return d, m


def overlay_cues(ov):
    click = min(ov["t1"] - ov["t0"] - 1.0, float(ov.get("p", {}).get("click", 1.25)))
    return [(0.02, "whoosh_s"), (click, "mouse_click"), (click + 0.25, "bell_chime")]
