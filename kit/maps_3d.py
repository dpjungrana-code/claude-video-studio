"""v2 3D satellite / city map flyovers: headless Chromium + MapLibre GL JS, zero API keys.

Styles (scene p.style):
  satellite_3d   Esri World Imagery + AWS Terrarium DEM terrain (exaggerated) + crisp vector
                 place labels (OpenFreeMap) + optional dark cinematic grade (p.grade = "dark")
  buildings_3d   OpenFreeMap / OpenStreetMap vector tiles, real fill-extrusion 3D buildings,
                 p.theme "slate" (dark documentary slate + crimson) | "navy" (clean modern)
  dark_tactical  minimal dark vector map, glowing borders, grid + coordinates read-out,
                 high-contrast route (suspense / case files)

Scene p (all optional except `to`):
  terrain     "auto" (default: on when to.zoom <= 13) | true | false      antialias  false (MSAA, ~2.5x slower)
  from / to   {"lat", "lng", "zoom", "pitch" (<= 65), "bearing"}   (from: auto pull-back)
  place, label, sub, year      floating glass label (label may be Nepali)
  route       [[lng, lat], ...] | "arc" (great-circle from -> to) ; route_kind flight|road|rail
  pins        [{"lat", "lng", "label"}]        extra small markers
  distance    true -> "1,234 km" chip from the route length
  terrain, exaggeration, grade ("dark" | "clean"), theme ("slate" | "navy")

The camera is eased (smootherstep, with a zoom arc for long moves) and set per frame with
jumpTo; every frame waits until its tiles are loaded, so the result is deterministic.
Rendered clips are cached by content hash in <work>/cache/maps/.  If WebGL or the tile
servers fail / rate-limit, a clean fallback (Esri static tile mosaic -- or a drawn grid map
when offline -- with an animated push-in, route, pulsing pin and label) is rendered in Python,
so a render never crashes.  Attribution lines are added to credits.txt by the engine.
"""
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import plates as PL

MAPLIBRE = "4.7.1"
VERSION = "maps3"
STYLES = ("satellite_3d", "buildings_3d", "dark_tactical")
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
TERRARIUM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
OFM = "https://tiles.openfreemap.org/planet"
OFM_GLYPHS = "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf"
CREDITS = {
    "satellite_3d": ["Satellite imagery: Esri World Imagery (Esri, Maxar, Earthstar Geographics)",
                     "Terrain: AWS Terrain Tiles (Mapzen, USGS, SRTM)",
                     "Map labels: OpenFreeMap / OpenMapTiles / OpenStreetMap contributors (ODbL)"],
    "buildings_3d": ["Map data: OpenFreeMap / OpenMapTiles / OpenStreetMap contributors (ODbL)"],
    "dark_tactical": ["Map data: OpenFreeMap / OpenMapTiles / OpenStreetMap contributors (ODbL)"],
    "fallback": ["Satellite imagery: Esri World Imagery (Esri, Maxar, Earthstar Geographics)"],
}
UA = "claude-video-studio-maps/2.0 (open-source documentary tool)"


# ====================================================================== geometry
def haversine_km(a, b):
    (lng1, lat1), (lng2, lat2) = a, b
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))


def great_circle(a, b, n=96):
    """[[lng, lat]] along the great circle a -> b (for flight paths)."""
    (lng1, lat1), (lng2, lat2) = [(math.radians(x), math.radians(y)) for x, y in (a, b)]
    v1 = np.array([math.cos(lat1) * math.cos(lng1), math.cos(lat1) * math.sin(lng1), math.sin(lat1)])
    v2 = np.array([math.cos(lat2) * math.cos(lng2), math.cos(lat2) * math.sin(lng2), math.sin(lat2)])
    om = math.acos(max(-1.0, min(1.0, float(v1 @ v2))))
    if om < 1e-6:
        return [list(a), list(b)]
    out, prev = [], None
    for k in range(n + 1):
        u = k / n
        v = (math.sin((1 - u) * om) * v1 + math.sin(u * om) * v2) / math.sin(om)
        lng, lat = math.degrees(math.atan2(v[1], v[0])), math.degrees(math.asin(v[2]))
        if prev is not None:                                     # keep it continuous over the antimeridian
            while lng - prev > 180:
                lng -= 360
            while lng - prev < -180:
                lng += 360
        out.append([round(lng, 5), round(lat, 5)])
        prev = lng
    return out


def route_km(route):
    return sum(haversine_km(route[k], route[k + 1]) for k in range(len(route) - 1))


def _cam(d, default):
    c = dict(default)
    c.update({k: v for k, v in (d or {}).items() if v is not None})
    return c


def plan(p, dur):
    """Resolved camera keyframes + timing schedule (seconds) shared by the page, the fallback
    and the SFX cues."""
    to = _cam(p.get("to"), dict(zoom=14.5, pitch=58, bearing=-20))
    if "lat" not in to or "lng" not in to:
        raise ValueError("map_3d_flyover needs p.to.lat / p.to.lng")
    to["pitch"] = min(float(to.get("pitch", 58)), 68.0)
    fr = p.get("from")
    if fr and "lat" in fr:
        fr = _cam(fr, dict(zoom=max(2.0, to["zoom"] - 4), pitch=20, bearing=to["bearing"] - 25))
    else:                                                        # auto pull-back over the same spot
        fr = dict(lat=to["lat"], lng=to["lng"], zoom=max(2.0, to["zoom"] - 3.2), pitch=12,
                  bearing=to.get("bearing", 0) - 35)
    fr["pitch"] = min(float(fr.get("pitch", 20)), 68.0)
    route = p.get("route")
    if route == "arc":
        route = great_circle((fr["lng"], fr["lat"]), (to["lng"], to["lat"]))
    elif isinstance(route, list) and len(route) >= 2:
        route = [[float(x), float(y)] for x, y in route]
    else:
        route = None
    T = max(2.0, float(dur))
    s = dict(fly0=0.0, fly1=T * p.get("fly_end", 0.80), route0=T * 0.12, route1=T * 0.72,
             pin=T * p.get("pin_at", 0.58), label=T * p.get("label_at", 0.66), T=T)
    km = route_km(route) if route else haversine_km((fr["lng"], fr["lat"]), (to["lng"], to["lat"]))
    pin = p.get("pin") if isinstance(p.get("pin"), dict) and "lat" in p["pin"] else (
        dict(lng=route[-1][0], lat=route[-1][1]) if route else dict(lat=to["lat"], lng=to["lng"]))
    return dict(fr=fr, to=to, route=route, km=km, s=s, pin=pin)


def cues(scene):
    """Semantic SFX cues (local seconds) for the genre mixer."""
    try:
        pl = plan(scene.get("p", {}), scene["dur"])
    except ValueError:
        return []
    s = pl["s"]
    out = [(0.0, "whoosh"), (s["pin"] + 0.05, "pin"), (s["label"], "reveal" if scene["p"].get("reveal") else "node")]
    if pl["route"]:
        out.append((s["route0"], "slide"))
    return [(t, k) for t, k in out if t < scene["dur"]]


# ====================================================================== HTML (MapLibre)
def _style_json(style, p, theme):
    vec = {"type": "vector", "url": OFM}
    dark = style == "dark_tactical"
    lab_col = "#ffffff" if style == "satellite_3d" else (theme["text"] if dark else "#f3efe6")
    labels = [
        {"id": "places", "type": "symbol", "source": "omt", "source-layer": "place",
         "filter": ["in", ["get", "class"], ["literal", ["city", "town", "country", "state", "suburb", "village"]]],
         "layout": {"text-field": ["coalesce", ["get", "name:latin"], ["get", "name"]],
                    "text-font": ["Noto Sans Bold"],
                    "text-size": ["interpolate", ["linear"], ["zoom"], 3, 12, 8, 15, 14, 19],
                    "text-letter-spacing": 0.06, "text-transform": "uppercase" if dark else "none",
                    "text-max-width": 9},
         "paint": {"text-color": lab_col, "text-halo-color": "rgba(0,0,0,0.85)", "text-halo-width": 1.6,
                   "text-halo-blur": 0.6, "text-opacity": 0.92}}]
    st = {"version": 8, "glyphs": OFM_GLYPHS, "sources": {}, "layers": []}
    if style == "satellite_3d":
        dpr_tile = 256
        st["sources"]["sat"] = {"type": "raster", "tiles": [ESRI], "tileSize": dpr_tile, "maxzoom": 19}
        st["sources"]["omt"] = vec
        dk = p.get("grade", "dark") == "dark"
        st["layers"] = [{"id": "bg", "type": "background", "paint": {"background-color": "#05080c"}},
                        {"id": "sat", "type": "raster", "source": "sat",
                         "paint": {"raster-fade-duration": 0, "raster-saturation": -0.25 if dk else 0.05,
                                   "raster-contrast": 0.12 if dk else 0.05,
                                   "raster-brightness-max": 0.82 if dk else 1.0}}]
        if _terrain_on(p, p.get("to") or {}):
            st["sources"]["dem"] = {"type": "raster-dem", "tiles": [TERRARIUM], "encoding": "terrarium",
                                    "tileSize": 256, "maxzoom": 13}
        st["layers"] += labels
        return st
    st["sources"]["omt"] = vec
    if style == "buildings_3d":
        navy = p.get("theme", "slate") == "navy"
        bg, water, land, road, bld, top = (("#0d1b33", "#0a2547", "#12233f", "#2a4672", "#22406e", "#5f86c4") if navy
                                           else ("#14191f", "#0c1218", "#1a2027", "#3a434d", "#2b333c", "#b82924"))
        st["layers"] = [
            {"id": "bg", "type": "background", "paint": {"background-color": bg}},
            {"id": "water", "type": "fill", "source": "omt", "source-layer": "water", "paint": {"fill-color": water}},
            {"id": "park", "type": "fill", "source": "omt", "source-layer": "park",
             "paint": {"fill-color": land, "fill-opacity": 0.8}},
            {"id": "roads", "type": "line", "source": "omt", "source-layer": "transportation",
             "filter": ["in", ["get", "class"], ["literal", ["motorway", "trunk", "primary", "secondary", "tertiary",
                                                            "minor", "rail", "transit"]]],
             "paint": {"line-color": road, "line-width": ["interpolate", ["exponential", 1.6], ["zoom"], 10, 0.4, 16, 6],
                       "line-opacity": 0.9}},
            {"id": "bld", "type": "fill-extrusion", "source": "omt", "source-layer": "building", "minzoom": 12,
             "paint": {"fill-extrusion-color": ["interpolate", ["linear"], ["coalesce", ["get", "render_height"], 8],
                                                0, bld, 60, mix_hex(bld, top, 0.45), 200, top],
                       "fill-extrusion-height": ["coalesce", ["get", "render_height"], 8],
                       "fill-extrusion-base": ["coalesce", ["get", "render_min_height"], 0],
                       "fill-extrusion-opacity": 0.92, "fill-extrusion-vertical-gradient": True}},
        ] + labels
        st["light"] = {"anchor": "map", "position": [1.3, 200, 40], "color": "#fff3e0", "intensity": 0.45}
        return st
    # dark_tactical
    acc, acc2 = theme["accent"], theme["accent2"]
    st["layers"] = [
        {"id": "bg", "type": "background", "paint": {"background-color": "#05090c"}},
        {"id": "water", "type": "fill", "source": "omt", "source-layer": "water", "paint": {"fill-color": "#0a141a"}},
        {"id": "land", "type": "fill", "source": "omt", "source-layer": "landcover",
         "paint": {"fill-color": "#0b1115", "fill-opacity": 0.6}},
        {"id": "roads", "type": "line", "source": "omt", "source-layer": "transportation",
         "filter": ["in", ["get", "class"], ["literal", ["motorway", "trunk", "primary", "secondary", "rail"]]],
         "paint": {"line-color": "#1d3540", "line-width": ["interpolate", ["linear"], ["zoom"], 8, 0.4, 16, 2.4]}},
        {"id": "bld", "type": "fill-extrusion", "source": "omt", "source-layer": "building", "minzoom": 13,
         "paint": {"fill-extrusion-color": "#0f1c22", "fill-extrusion-height": ["coalesce", ["get", "render_height"], 6],
                   "fill-extrusion-opacity": 0.85}},
        {"id": "border_glow", "type": "line", "source": "omt", "source-layer": "boundary",
         "filter": ["all", ["<=", ["get", "admin_level"], 4], ["!=", ["get", "maritime"], 1]],
         "paint": {"line-color": acc2, "line-width": 7, "line-blur": 6, "line-opacity": 0.35}},
        {"id": "border", "type": "line", "source": "omt", "source-layer": "boundary",
         "filter": ["all", ["<=", ["get", "admin_level"], 4], ["!=", ["get", "maritime"], 1]],
         "paint": {"line-color": acc2, "line-width": 1.3, "line-opacity": 0.9}},
    ] + labels
    _ = acc
    return st


def _terrain_on(p, to):
    """3D terrain costs ~5x per frame in software WebGL: "auto" (default) = only for landscape
    shots (destination zoom <= 13: mountains, valleys, regions); true / false force it."""
    t = p.get("terrain", "auto")
    if t == "auto":
        return float((to or {}).get("zoom", 14)) <= 13.0
    return bool(t)


def map_scale(ow):
    """Device scale for map pages: 1.0 at 1080p, 1.5 at 4K (imagery tiles carry no more detail
    at 2x; lanczos to 3840) -- STUDIO_MAP_SCALE overrides."""
    env = os.environ.get("STUDIO_MAP_SCALE")
    return float(env) if env else min(ow / 1920.0, 1.5)


def mix_hex(a, b, t):
    a = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join("%02x" % round(a[i] * (1 - t) + b[i] * t) for i in range(3))


PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<link href="https://unpkg.com/maplibre-gl@__V__/dist/maplibre-gl.css" rel="stylesheet">
<style>
__GF__
__FACES__
html,body{margin:0;width:1920px;height:1080px;overflow:hidden;background:#05080c;font-family:__FONT__}
#map{position:absolute;inset:0}
.maplibregl-ctrl-attrib,.maplibregl-ctrl-logo{display:none!important}
#grade{position:absolute;inset:0;pointer-events:none;
  background:radial-gradient(ellipse 75% 70% at 50% 46%,rgba(0,0,0,0) 45%,rgba(0,0,0,.62) 100%),
             linear-gradient(180deg,rgba(0,0,0,.35) 0%,rgba(0,0,0,0) 22%,rgba(0,0,0,0) 70%,rgba(0,0,0,.45) 100%)}
#grid{position:absolute;inset:0;pointer-events:none;opacity:0;
  background-image:linear-gradient(rgba(79,209,197,.10) 1px,transparent 1px),linear-gradient(90deg,rgba(79,209,197,.10) 1px,transparent 1px);
  background-size:96px 96px}
#scan{position:absolute;inset:0;pointer-events:none;opacity:0;background:repeating-linear-gradient(0deg,rgba(255,255,255,.025) 0 2px,transparent 2px 4px)}
.pin{position:absolute;left:0;top:0;width:0;height:0;pointer-events:none}
.pin .ring{position:absolute;border-radius:50%;border:3px solid var(--acc);left:0;top:0;transform:translate(-50%,-50%)}
.pin .shadow{position:absolute;width:46px;height:16px;border-radius:50%;background:rgba(0,0,0,.55);filter:blur(5px);transform:translate(-50%,-50%)}
.pin .head{position:absolute;width:44px;height:44px;left:-22px;top:-82px;border-radius:50% 50% 50% 0;transform:rotate(-45deg);
  background:radial-gradient(circle at 35% 30%,#fff6 0,#fff0 38%),linear-gradient(135deg,var(--acc),var(--acc-d));
  box-shadow:0 0 26px var(--acc),inset -4px -6px 10px rgba(0,0,0,.35)}
.pin .head:after{content:"";position:absolute;width:16px;height:16px;left:14px;top:14px;border-radius:50%;background:#fff;opacity:.92}
.pin .stem{position:absolute;width:3px;height:40px;left:-1.5px;top:-40px;background:linear-gradient(var(--acc),rgba(255,255,255,0))}
.glass{position:absolute;left:0;top:0;padding:22px 30px 22px 26px;border-radius:22px;color:#fff;min-width:260px;
  background:linear-gradient(135deg,rgba(255,255,255,.16),rgba(255,255,255,.05));border:1.5px solid rgba(255,255,255,.28);
  box-shadow:0 24px 60px rgba(0,0,0,.45),inset 0 1px 0 rgba(255,255,255,.35);
  backdrop-filter:blur(18px) saturate(140%);-webkit-backdrop-filter:blur(18px) saturate(140%);white-space:nowrap}
.glass .bar{position:absolute;left:0;top:18px;bottom:18px;width:6px;border-radius:0 6px 6px 0;background:var(--acc);box-shadow:0 0 18px var(--acc)}
.glass .k{font-size:22px;letter-spacing:.24em;text-transform:uppercase;opacity:.75;font-weight:700;margin-left:10px}
.glass .t{font-size:54px;font-weight:800;line-height:1.12;margin:4px 0 2px 10px;text-shadow:0 2px 12px rgba(0,0,0,.5)}
.glass .s{font-size:28px;font-weight:600;opacity:.88;margin-left:10px}
.chip{position:absolute;padding:10px 20px;border-radius:999px;background:var(--acc);color:#0b0b0b;font-weight:800;font-size:30px;
  box-shadow:0 8px 24px rgba(0,0,0,.4)}
#coords{position:absolute;right:56px;bottom:54px;font:600 24px 'JetBrains Mono',ui-monospace,monospace;color:var(--acc2);opacity:0;
  letter-spacing:.08em;text-shadow:0 0 12px rgba(0,0,0,.8)}
#yr{position:absolute;left:64px;top:56px;font-weight:800;font-size:40px;color:#fff;opacity:0;letter-spacing:.12em;
  padding:8px 18px;border-left:6px solid var(--acc);background:rgba(0,0,0,.35)}
.mini{position:absolute;padding:6px 14px;border-radius:10px;background:rgba(0,0,0,.55);color:#fff;font-weight:700;font-size:24px;
  transform:translate(-50%,-150%);border:1px solid rgba(255,255,255,.25)}
.mdot{position:absolute;width:16px;height:16px;border-radius:50%;background:var(--acc2);transform:translate(-50%,-50%);box-shadow:0 0 14px var(--acc2)}
</style></head><body>
<div id="map"></div><div id="grid"></div><div id="scan"></div><div id="grade"></div>
<div class="pin" id="pin"><div class="shadow"></div><div class="ring" id="r1"></div><div class="ring" id="r2"></div><div class="stem"></div><div class="head" id="head"></div></div>
<div class="glass" id="lab"><div class="bar"></div><div class="k" id="labk"></div><div class="t" id="labt"></div><div class="s" id="labs"></div></div>
<div class="chip" id="km"></div><div id="coords"></div><div id="yr"></div>
<div id="extra"></div>
<script src="https://unpkg.com/maplibre-gl@__V__/dist/maplibre-gl.js"></script>
<script>
const D = __DATA__;
const root = document.documentElement.style;
root.setProperty('--acc', D.acc); root.setProperty('--acc-d', D.accd); root.setProperty('--acc2', D.acc2);
const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x)), lerp=(a,b,u)=>a+(b-a)*u;
const ss=u=>{u=clamp(u);return u*u*u*(u*(u*6-15)+10)};
const eo=u=>{u=clamp(u);return 1-Math.pow(1-u,3)};
const back=u=>{u=clamp(u);const c=1.70158;return 1+(c+1)*Math.pow(u-1,3)+c*Math.pow(u-1,2)};
function merc(lng,lat){const s=Math.sin(lat*Math.PI/180);return [ (lng+180)/360, 0.5-Math.log((1+s)/(1-s))/(4*Math.PI)]}
function unmerc(x,y){const lng=x*360-180;const n=Math.PI-2*Math.PI*y;return [lng,180/Math.PI*Math.atan(0.5*(Math.exp(n)-Math.exp(-n)))]}
const A=D.fr, B=D.to, S=D.s;
const ma=merc(A.lng,A.lat), mb=merc(B.lng,B.lat);
const span=Math.hypot(mb[0]-ma[0],mb[1]-ma[1]);
const arc=Math.max(0,Math.min(5,Math.log2(span*Math.pow(2,Math.min(A.zoom,B.zoom))+1e-9)-1.2));
function camAt(t){
  const u=ss((t-S.fly0)/(S.fly1-S.fly0));
  const x=lerp(ma[0],mb[0],u), y=lerp(ma[1],mb[1],u);
  const z=lerp(A.zoom,B.zoom,u)-arc*Math.sin(Math.PI*u)*0.9;
  const hold=clamp((t-S.fly1)/(S.T-S.fly1+1e-6));
  return {center:unmerc(x,y),zoom:z+0.18*eo(hold),pitch:lerp(A.pitch,B.pitch,u),bearing:lerp(A.bearing,B.bearing,u)+4*hold};
}
let ready=false, tilesErr=0, tilesOk=0;
const map=new maplibregl.Map({container:'map',style:D.style,interactive:false,attributionControl:false,fadeDuration:0,
  preserveDrawingBuffer:true,maxTileCacheSize:3000,antialias:!!D.aa,center:[A.lng,A.lat],zoom:A.zoom,pitch:A.pitch,bearing:A.bearing,maxPitch:85});
map.on('error',e=>{tilesErr++;});
map.on('data',e=>{if(e.dataType==='source'&&e.tile)tilesOk++;});
function lineTo(u){
  if(!D.route) return {type:'FeatureCollection',features:[]};
  const R=D.route; const n=R.length-1; const f=clamp(u)*n; const k=Math.floor(f);
  const pts=R.slice(0,k+1);
  if(k<n){const a=R[k],b=R[k+1],r=f-k;pts.push([lerp(a[0],b[0],r),lerp(a[1],b[1],r)])}
  return {type:'FeatureCollection',features:[{type:'Feature',geometry:{type:'LineString',coordinates:pts.length>1?pts:[pts[0],pts[0]]}}]};
}
function headAt(u){
  if(!D.route) return {type:'FeatureCollection',features:[]};
  const g=lineTo(u).features[0].geometry.coordinates; const p=g[g.length-1];
  return {type:'FeatureCollection',features:[{type:'Feature',geometry:{type:'Point',coordinates:p}}]};
}
map.on('load',()=>{
  try{ if(D.sky) map.setSky(D.sky) }catch(e){}
  map.addSource('route',{type:'geojson',data:lineTo(0)});
  map.addSource('head',{type:'geojson',data:headAt(0)});
  const dash = D.routeKind==='rail' ? [2,1.2] : null;
  map.addLayer({id:'route-glow',type:'line',source:'route',layout:{'line-cap':'round','line-join':'round'},paint:{'line-color':D.routeCol,'line-width':22,'line-blur':16,'line-opacity':.55}});
  map.addLayer({id:'route-mid',type:'line',source:'route',layout:{'line-cap':'round','line-join':'round'},paint:{'line-color':D.routeCol,'line-width':8,'line-blur':2,'line-opacity':.9}});
  const core={id:'route-core',type:'line',source:'route',layout:{'line-cap':'round','line-join':'round'},paint:{'line-color':'#ffffff','line-width':3}};
  if(dash) core.paint['line-dasharray']=dash;
  map.addLayer(core);
  map.addLayer({id:'head',type:'circle',source:'head',paint:{'circle-radius':9,'circle-color':'#fff','circle-blur':.15,'circle-stroke-color':D.routeCol,'circle-stroke-width':5}});
  ready=true;
});
const $=id=>document.getElementById(id);
$('labk').textContent=D.kicker||''; $('labt').textContent=D.label||''; $('labs').textContent=D.sub||'';
if(!D.label&&!D.kicker){$('lab').style.display='none'}
$('km').textContent=D.kmText||''; if(!D.kmText) $('km').style.display='none';
$('yr').textContent=D.year||''; if(!D.year) $('yr').style.display='none';
if(D.tactical){$('grid').style.opacity=1;$('scan').style.opacity=1;$('coords').style.opacity=.95}
const extras=(D.pins||[]).map(p=>{const d=document.createElement('div');d.className='mdot';const l=document.createElement('div');l.className='mini';l.textContent=p.label||'';
  $('extra').appendChild(d);$('extra').appendChild(l);return {p,d,l}});
let lastData=performance.now();
for(const ev of ['data','dataloading','sourcedataloading','styledata']) map.on(ev,()=>{lastData=performance.now()});
function frameReady(ms){
  // ready = everything loaded, or the network has been quiet for 300 ms (a missing tile -- 404
  // over the sea, a rate-limited one -- must not stall every frame until the timeout)
  return new Promise(res=>{const t0=performance.now();
    const chk=()=>{const now=performance.now();
      const done=(map.loaded()&&map.areTilesLoaded())||(now-t0>90&&now-lastData>300);
      if(done||now-t0>ms){requestAnimationFrame(()=>requestAnimationFrame(()=>res(done?'ok':'timeout')));}
      else setTimeout(chk,16)}; chk();});
}
function terrainAt(z){ if(!D.terrain) return; const e=D.exag*Math.max(0,Math.min(1,(D.tz1-z)/(D.tz1-D.tz0)));
  const q=Math.round(e*20)/20; if(q!==window.__exag){window.__exag=q; try{map.setTerrain(q>0.02?{source:'dem',exaggeration:q}:null)}catch(err){}}}
function deg(v,p,n){return Math.abs(v).toFixed(4)+'° '+(v>=0?p:n)}
window.seek=async function(t){
  const c=camAt(t); terrainAt(c.zoom); map.jumpTo(c);
  const ru=eo((t-S.route0)/(S.route1-S.route0));
  if(ready){map.getSource('route').setData(lineTo(ru)); map.getSource('head').setData(headAt(ru));
    map.setPaintProperty('head','circle-opacity',ru>0&&ru<1?1:0);map.setPaintProperty('head','circle-stroke-opacity',ru>0&&ru<1?1:0);}
  const r=await frameReady(t===0?20000:D.frameMs);
  // overlays follow the map projection of the target
  const P=map.project([D.pin.lng,D.pin.lat]);
  const pu=(t-S.pin)/0.55, pa=clamp(pu*3), drop=1-back(pu);
  const pin=$('pin'); pin.style.opacity=pa; pin.style.transform=`translate(${P.x}px,${P.y-160*drop}px)`;
  const ph=((t-S.pin)%1.6+1.6)%1.6/1.6, ph2=((t-S.pin-0.8)%1.6+1.6)%1.6/1.6;
  for(const [id,q] of [['r1',ph],['r2',ph2]]){const e=$(id);const s=20+q*150;e.style.width=s+'px';e.style.height=s*0.42+'px';e.style.opacity=(t>S.pin?(1-q)*0.9:0)}
  const lu=eo((t-S.label)/0.6), lab=$('lab');
  const w=lab.offsetWidth, h=lab.offsetHeight;
  let lx=P.x+70, ly=P.y-150-h/2; if(lx+w>1860) lx=P.x-70-w; ly=clamp(ly,60,820-h);
  lab.style.opacity=lu; lab.style.transform=`translate(${lx+(1-lu)*40}px,${ly}px)`; lab.style.filter=`blur(${(1-lu)*10}px)`;
  const ku=eo((t-S.label-0.35)/0.5), km=$('km');
  km.style.opacity=ku; km.style.transform=`translate(${lx+10}px,${ly+h+18+(1-ku)*20}px)`;
  $('yr').style.opacity=eo((t-0.35)/0.6);
  for(const x of extras){const Q=map.project([x.p.lng,x.p.lat]);const a=eo((t-S.pin+0.3)/0.5);
    x.d.style.left=Q.x+'px';x.d.style.top=Q.y+'px';x.d.style.opacity=a;x.l.style.left=Q.x+'px';x.l.style.top=Q.y+'px';x.l.style.opacity=a}
  if(D.tactical){const ce=map.getCenter();$('coords').textContent=deg(ce.lat,'N','S')+'   '+deg(ce.lng,'E','W')+'   Z '+map.getZoom().toFixed(1)}
  return r;
};
let warm=0;
map.on('idle',()=>{ if(!window.__ready && ready){ window.__ready=true } });
setTimeout(()=>{ if(!window.__ready){ window.__failed = ready ? '' : ('style/WebGL not ready, errors '+tilesErr) ; if(ready) window.__ready=true } }, 45000);
window.__stats=()=>({tilesErr,tilesOk});
</script></body></html>"""


def page_html(p, dur, theme, out_html):
    pl = plan(p, dur)
    style = p.get("style", "satellite_3d")
    if style not in STYLES:
        style = "satellite_3d"
    acc = p.get("accent") or (theme["accent2"] if style == "satellite_3d" else theme["accent"])
    km = pl["km"]
    km_txt = None
    if p.get("distance") and km > 0.5:
        km_txt = ("%s km" % format(int(round(km)), ",")) if km >= 10 else "%.1f km" % km
    data = dict(style=_style_json(style, p, theme), fr=pl["fr"], to=pl["to"], s=pl["s"], route=pl["route"], pin=pl["pin"],
                routeKind=p.get("route_kind", "road"), routeCol=p.get("route_color") or theme["accent"],
                acc=acc, accd=mix_hex(acc, "#000000", 0.35), acc2=theme["accent2"],
                kicker=p.get("kicker") or p.get("place") or "", label=p.get("label") or "",
                sub=p.get("sub") or "", year=str(p.get("year") or ""), kmText=km_txt, pins=p.get("pins") or [],
                tactical=style == "dark_tactical", frameMs=int(p.get("frame_timeout_ms", 6000)),
                terrain=style == "satellite_3d" and _terrain_on(p, pl["to"]), aa=bool(p.get("antialias", False)),
                exag=float(p.get("exaggeration", 1.4)), tz0=float(p.get("terrain_full_zoom", 10.5)),
                tz1=float(p.get("terrain_off_zoom", 14.5)),
                sky={"sky-color": "#0b1a2e", "horizon-color": "#28405e", "fog-color": "#0d1522",
                     "sky-horizon-blend": 0.6, "horizon-fog-blend": 0.7, "fog-ground-blend": 0.4,
                     "atmosphere-blend": 0.6} if style != "dark_tactical" else None)
    html = (PAGE.replace("__V__", MAPLIBRE).replace("__GF__", PL.google_fonts_css()).replace("__FACES__", PL.font_faces_css())
            .replace("__FONT__", PL.FONT_STACK).replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    open(out_html, "w", encoding="utf-8").write(html)
    return pl


# ====================================================================== plate render
def spec(scene, theme):
    """Everything that changes the picture -> cache key input."""
    return dict(v=VERSION, type="map_3d_flyover", p=scene.get("p", {}), dur=round(scene["dur"], 3), theme=theme)


def render_plate(scene, theme, out_mp4, key, ow, oh, cache_dir, times=None, log=print):
    """Render the flyover to a plate (times=None: every frame of the scene).  Returns
    ("maplibre" | "fallback", path).  Never raises for network / WebGL problems."""
    dur = scene["dur"]
    n = max(1, int(round(dur * PL.FPS)))
    times = [k / PL.FPS for k in range(n)] if times is None else times
    html = os.path.join(cache_dir, "html", "map_%s.html" % key)
    t0 = time.time()
    if PL.have_browser():
        try:
            page_html(scene["p"], dur, theme, html)
            pg = PL.Page(scale=map_scale(ow))
            wr = None
            try:
                pg.open(html, ready_timeout=60)
                st = pg.page.evaluate("() => window.__stats()")
                if st["tilesOk"] < 2 and st["tilesErr"] > 3:
                    raise RuntimeError("tile servers unreachable (%s)" % st)
                wr = PL.PlateWriter(out_mp4, ow, oh, key)
                to = 0
                for k, t in enumerate(times):
                    r = pg.seek(t, timeout_ms=30000 if k == 0 else 12000)
                    to += r == "timeout"
                    wr.write(pg.shot(jpeg=ow > 1920))
                st = pg.page.evaluate("() => window.__stats()")
                if st["tilesOk"] < 2:
                    raise RuntimeError("no map tiles loaded (%s)" % st)
                wr.close()
                log("    map %s  %d frames, %.0fs (maplibre, %d slow frames, tiles ok %d / err %d)" % (
                    os.path.basename(out_mp4), len(times), time.time() - t0, to, st["tilesOk"], st["tilesErr"]))
                return "maplibre", out_mp4
            except Exception:
                if wr is not None:
                    wr.abort()
                raise
            finally:
                pg.close()
        except Exception as e:                                     # noqa: BLE001
            log("    map 3D failed (%s) -> static fallback" % str(e).splitlines()[0][:160])
    fb = render_fallback(scene, theme, out_mp4, key, ow, oh, cache_dir, times)
    log("    map %s  %d frames, %.0fs (fallback)" % (os.path.basename(out_mp4), len(times), time.time() - t0))
    return "fallback", fb


# ====================================================================== static fallback
def _tile_xy(lat, lng, z):
    n = 2 ** z
    x = (lng + 180.0) / 360.0 * n
    s = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


def _get_tile(z, x, y, tdir):
    p = os.path.join(tdir, "%d_%d_%d.jpg" % (z, x, y))
    if os.path.exists(p) and os.path.getsize(p) > 200:
        return p
    url = ESRI.format(z=z, x=x, y=y)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=20) as r:
            data = r.read()
        if len(data) < 200:
            return None
        open(p, "wb").write(data)
        return p
    except Exception:                                              # noqa: BLE001
        return None


def mosaic(lat, lng, z, wpx, hpx, tdir):
    """Esri imagery mosaic (RGB float) of wpx x hpx centred on lat/lng at zoom z, or None."""
    import cv2
    os.makedirs(tdir, exist_ok=True)
    cx, cy = _tile_xy(lat, lng, z)
    nx, ny = int(math.ceil(wpx / 256 / 2)) + 1, int(math.ceil(hpx / 256 / 2)) + 1
    tx0, ty0 = int(cx) - nx, int(cy) - ny
    jobs = [(tx, ty) for ty in range(ty0, ty0 + 2 * ny + 1) for tx in range(tx0, tx0 + 2 * nx + 1)]
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(lambda q: _get_tile(z, q[0] % (2 ** z), q[1], tdir) if 0 <= q[1] < 2 ** z else None, jobs))
    if sum(g is not None for g in got) < 0.6 * len(got):
        return None
    big = np.zeros(((2 * ny + 1) * 256, (2 * nx + 1) * 256, 3), np.uint8)
    for (tx, ty), g in zip(jobs, got):
        if g:
            im = cv2.imread(g)
            if im is not None:
                big[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = im[:256, :256]
    px, py = (cx - tx0) * 256, (cy - ty0) * 256
    x0, y0 = int(px - wpx / 2), int(py - hpx / 2)
    crop = big[max(0, y0):y0 + hpx, max(0, x0):x0 + wpx]
    if crop.shape[0] < hpx or crop.shape[1] < wpx:
        crop = cv2.resize(crop, (wpx, hpx))
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (tx0, ty0, x0, y0)


def _drawn_map(wpx, hpx, theme, seed=3):
    """Offline: dark grid 'chart' with soft terrain noise (no data, no network)."""
    import cv2
    rng = np.random.RandomState(seed)
    n = cv2.GaussianBlur(rng.normal(0, 1, (hpx // 8, wpx // 8)).astype(np.float32), (0, 0), 6)
    n = cv2.resize(n, (wpx, hpx))
    c0, c1 = np.array(_rgb(theme["bg0"])), np.array(_rgb(theme["bg1"]))
    img = c0 + (c1 - c0) * np.clip(0.5 + n * 2.5, 0, 1)[..., None]
    g = np.zeros((hpx, wpx), np.float32)
    step = max(32, wpx // 20)
    for x in range(0, wpx, step):
        g[:, x:x + 1] = 1
    for y in range(0, hpx, step):
        g[y:y + 1, :] = 1
    img += (cv2.GaussianBlur(g, (0, 0), 0.8) * 0.06)[..., None] * np.array(_rgb(theme["accent2"]))
    return img.astype(np.float32)


def _rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def render_fallback(scene, theme, out_mp4, key, ow, oh, cache_dir, times):
    """Python-only flyover: tile mosaic (or drawn chart) + eased push-in, route, pin, label."""
    import cv2
    from . import doc_kit as D
    p = scene["p"]
    pl = plan(p, scene["dur"])
    to, fr, s = pl["to"], pl["fr"], pl["s"]
    style = p.get("style", "satellite_3d")
    z = int(max(3, min(17, round(to["zoom"]) - 1)))
    W2, H2 = int(ow * 1.6), int(oh * 1.6)
    zt = z + (1 if ow > 1920 else 0)
    mz = None
    try:
        mz = mosaic(to["lat"], to["lng"], zt, W2, H2, os.path.join(cache_dir, "tiles"))
    except Exception:                                              # noqa: BLE001
        mz = None
    if mz is not None:
        base, (tx0, ty0, x0, y0) = mz
        g = base @ np.array([0.299, 0.587, 0.114], np.float32)
        if style == "dark_tactical":
            base = (g[..., None] * np.array(_rgb(theme["accent2"])) * 0.55 + base * 0.12) * 0.75
        elif style == "buildings_3d":
            base = (base * 0.35 + g[..., None] * 0.65) * 0.62
        else:
            base = base * 0.80 + g[..., None] * 0.08

        def to_px(lng, lat):
            x, y = _tile_xy(lat, lng, zt)
            return (x - tx0) * 256 - x0, (y - ty0) * 256 - y0
    else:
        base = _drawn_map(W2, H2, theme)
        mpp = 156543.03 * math.cos(math.radians(to["lat"])) / (2 ** zt)          # m per px at zt

        def to_px(lng, lat):
            dx = (lng - to["lng"]) * 111320 * math.cos(math.radians(to["lat"])) / mpp
            dy = -(lat - to["lat"]) * 110540 / mpp
            return W2 / 2 + dx, H2 / 2 + dy
    base = np.ascontiguousarray(base.astype(np.float32))
    tgt = np.array(to_px(to["lng"], to["lat"]))
    pin_px = np.array(to_px(pl["pin"]["lng"], pl["pin"]["lat"]))
    route_px = [to_px(x, y) for x, y in pl["route"]] if pl["route"] else None
    acc = np.array(_rgb(theme["accent"]), np.float32)
    acc2 = np.array(_rgb(theme["accent2"]), np.float32)
    K = ow / 1920.0
    lab_spr = None
    if p.get("label") or p.get("place"):
        lab_spr = D.text(p.get("label") or p.get("place"), 54, D.CREAM, shadow=3)
    sub_spr = D.text(p.get("sub"), 30, D.CREAM, bold=False) if p.get("sub") else None
    wr = PL.PlateWriter(out_mp4.replace(".mp4", "_fb.mp4") if not out_mp4.endswith("_fb.mp4") else out_mp4, ow, oh, key)
    try:
        for t in times:
            u = PL_smooth((t - s["fly0"]) / max(0.1, s["fly1"] - s["fly0"]))
            zoom = 0.62 + 0.38 * u + 0.03 * max(0.0, t - s["fly1"]) / max(0.1, s["T"] - s["fly1"])
            rot = (fr.get("bearing", 0) - to.get("bearing", 0)) * 0.05 * (1 - u)
            sc = zoom * (ow / W2) * 1.6
            M = cv2.getRotationMatrix2D((float(tgt[0]), float(tgt[1])), rot, sc)
            M[0, 2] += ow / 2 - tgt[0]
            M[1, 2] += oh * 0.47 - tgt[1]
            frm = cv2.warpAffine(base, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            if route_px:
                ru = 1 - (1 - min(1.0, max(0.0, (t - s["route0"]) / (s["route1"] - s["route0"])))) ** 3
                m = max(2, int(round(ru * (len(route_px) - 1))) + 1)
                pts = np.array([M @ np.array([x, y, 1.0]) for x, y in route_px[:m]], np.float32)
                glow = np.zeros((oh, ow), np.float32)
                cv2.polylines(glow, [pts.astype(np.int32)], False, 1.0, int(18 * K), cv2.LINE_AA)
                glow = cv2.GaussianBlur(glow, (0, 0), 10 * K)
                core = np.zeros((oh, ow), np.float32)
                cv2.polylines(core, [pts.astype(np.int32)], False, 1.0, max(2, int(5 * K)), cv2.LINE_AA)
                frm += glow[..., None] * acc * 0.8
                frm = frm * (1 - core[..., None]) + core[..., None] * 1.0
            P = M @ np.array([pin_px[0], pin_px[1], 1.0])
            pu = (t - s["pin"]) / 0.55
            if pu > 0:
                drop = (1 - min(1.0, pu)) ** 3 * 140 * K
                for ph in (((t - s["pin"]) % 1.6) / 1.6, ((t - s["pin"] + 0.8) % 1.6) / 1.6):
                    r = int((10 + 75 * ph) * K)
                    cv2.ellipse(frm, (int(P[0]), int(P[1])), (r, max(1, int(r * 0.42))), 0, 0, 360,
                                tuple(float(c) * (1 - ph) for c in acc), max(2, int(3 * K)), cv2.LINE_AA)
                cy = int(P[1] - 60 * K - drop)
                cv2.line(frm, (int(P[0]), int(P[1] - drop)), (int(P[0]), cy), tuple(map(float, acc)), max(2, int(3 * K)),
                         cv2.LINE_AA)
                cv2.circle(frm, (int(P[0]), cy), int(22 * K), tuple(map(float, acc)), -1, cv2.LINE_AA)
                cv2.circle(frm, (int(P[0]), cy), int(9 * K), (1.0, 1.0, 1.0), -1, cv2.LINE_AA)
            lu = min(1.0, max(0.0, (t - s["label"]) / 0.6))
            if lab_spr is not None and lu > 0:
                lu = 1 - (1 - lu) ** 3
                bw = D.dw(lab_spr) + 80
                bh = D.dh(lab_spr) + (D.dh(sub_spr) + 10 if sub_spr is not None else 0) + 50
                lx = min(P[0] / K + 70, 1860 - bw) + (1 - lu) * 40
                ly = max(60.0, min(820 - bh, P[1] / K - 150 - bh / 2))
                x0_, y0_, x1_, y1_ = [int(v * K) for v in (lx, ly, lx + bw, ly + bh)]
                x0_, y0_ = max(0, x0_), max(0, y0_)
                x1_, y1_ = min(ow, x1_), min(oh, y1_)
                if x1_ > x0_ and y1_ > y0_:
                    reg = frm[y0_:y1_, x0_:x1_]
                    frm[y0_:y1_, x0_:x1_] = reg + (cv2.GaussianBlur(reg, (0, 0), 14 * K) * 0.55 + 0.06 - reg) * lu
                    frm[y0_:y1_, x0_:x0_ + max(2, int(6 * K))] = frm[y0_:y1_, x0_:x0_ + max(2, int(6 * K))] * (1 - lu) + acc2 * lu
                D.blit(frm, lab_spr, lx + 30, ly + 22, anchor=(0, 0), alpha=lu)
                if sub_spr is not None:
                    D.blit(frm, sub_spr, lx + 30, ly + 30 + D.dh(lab_spr), anchor=(0, 0), alpha=lu * 0.9)
            wr.write(frm)
        return wr.close()
    except Exception:
        wr.abort()
        raise


def PL_smooth(u):  # noqa: N802
    u = min(1.0, max(0.0, u))
    return u * u * u * (u * (u * 6 - 15) + 10)
