#!/usr/bin/env python3
"""
Record a social video from Aero's own 3D viewer: 4:5, 1080 x 1350, 30 fps, H.264.

Every frame of flow in the video is a capture of the real tool, not a render
made for the occasion.  The script starts the web UI (``webui.py``) on a free
port, opens it in headless Chromium (WebGL2 on SwiftShader, so no GPU is
needed), fills in the case, runs it and waits for it to finish.  It then
hides the whole UI except the 3D view, stretches that to the 1080 x 1350
window, and plays a *storyboard* over it: beats of smoke, wake or vorticity,
each with a camera move and a text overlay (headline, captions, number chips),
and full-frame cards (a validation chart, the end card) between them.  Each
frame is a screenshot of the page; ffmpeg encodes them, and a contact sheet
(one frame a second) is written for review.

Why a virtual clock
-------------------
The viewer animates in real time: the smoke moves on by however long it has
been since the last frame, and the wake replay plays at its own rate.
Software WebGL takes seconds to draw a 1080 x 1350 frame, so filmed in real
time the smoke would lurch between frames and no two steps would be the same
length.  Instead Playwright's clock (``page.clock``) takes over the page's
timers: it is installed before the page loads and paused once the page is
up, and every captured frame moves it on by exactly 1/fps and runs exactly
one animation frame at that time.  However slowly a frame renders, the video
plays the animation at its true speed with every step the same length.  The
wake and vorticity replays are not left to run on: the storyboard sets where
each frame of them is.  Before frame 1 the smoke is run on for a while
(``preroll``) at a tiny render size, so the first frame already shows the
flow formed.  Frame times count from a fixed origin and the page's random
numbers are seeded, so two recordings of one run draw the same frames: that
is what ``--resume`` relies on.

Usage
-----
  python3 tools/record_video.py -o demo.mp4                 # built-in demo: a sphere, 8 s
  python3 tools/record_video.py story.py -o car.mp4         # a storyboard, Python or JSON
  python3 tools/record_video.py story.py --case case.json   # ... with another case
  python3 tools/record_video.py story.py --stills           # three stills a beat, no video
  python3 tools/record_video.py story.py -o car.mp4 --resume       # finish a capture that stopped
  python3 tools/record_video.py story.py -o car.mp4 --encode-only  # encode the frames already there

Writes ``car.mp4``, its frames (``car_frames/``), a contact sheet
(``car_contact.png``), the run's numbers (``car_run.json``) and its last
field as the viewer received it (``car_field.bin``: the web UI's /api/field
format, a JSON header line then the arrays it names).  A long run
(an hour) is fine: progress is printed while it goes and nothing times out,
not even a frame that takes a minute to draw.  If the capture stops part way
(a crash, Ctrl-C, SIGTERM: the web UI is stopped with it), ``--resume`` runs
the case again, checks that it gives the same field and the same overlays,
steps quickly through the frames already captured and captures the rest.

A storyboard is a dict -- ``STORYBOARD`` in a Python file, or a JSON object::

    {"case": {"mode": "3d", "shape": "mesh", "stl": "car.stl", "mesh_size": 40, ...},
     "preroll": 10.0,                # seconds of smoke before frame 1
     "values": {"refine_gap": "0.3%",
                "refine_chart": {"bar_chart": {"rows": [["Body only", 6, "5-7x", true], ...]}}},
     "beats": [
       {"duration": 3, "view": "smoke",
        "camera": {"from": {"yaw": -0.6, "pitch": 0.3, "zoom": 1.8, "target": [0.4, 0.3, 0.5]},
                   "to": {"yaw": -0.3}, "ease": "inout"},
        "overlay": "<div class='top'><div class='panel'><h1 class='headline'>...</h1></div></div>"},
       {"duration": 3, "view": "wake", "replay": [0.1, 1.0], "overlay": "..."},
       {"duration": 2.5, "view": null, "overlay": "<div class='card center'>{{refine_chart}}</div>"}],
     "overlays": [{"from": 1.5, "to": 6.0, "overlay": "<div class='bottom'>... a chip ...</div>"}]}

``case`` holds the property grid's values by element id (``mode``, ``shape``,
``re``, ``u0``, ``nx``, ``steps``, ``collision``, ``refine``, ``mesh_size``,
``mesh_orient``, ``mesh_rot_x`` ...) plus ``stl``, an STL to upload (relative
to the storyboard file).  ``view`` is ``smoke``, ``wake`` or ``vorticity``, or
null for a full-frame card; left out, the view goes on from the beat before.
A camera is ``{yaw, pitch, zoom, target}`` (radians; zoom 0.4-6; target is
where the camera looks, as fractions of the tunnel's x, y, z), either fixed
or ``from`` / ``to``; keys left out carry over from the beat before.

``replay`` (wake and vorticity) says which of the run's saved fields each
frame shows, as fractions of the way through them (0 is step 0, before the
flow has started, so an empty wake; 1 is the last): ``[from, to]`` plays that
stretch over the beat, ``start`` or a single fraction plays on from there at
the viewer's own rate (8 saved fields a second) and holds the last, and
``last`` (the default) holds the run's final field.  The replay never wraps.

Overlays are HTML styled by STYLE below; ``{{cd:.3f}}`` puts in a number from
the run (``cd``, ``cl``, ``downforce`` = -cl, ``cd_sem95``, ``re``, ``grid``,
``repo`` ...) or from ``values``; a value given as ``{"bar_chart": {...}}``
is drawn by ``bar_chart()`` (a Python storyboard can call it directly).
Every field is checked before the run, and the run must give each a value
before the capture starts.  A beat's overlay fades over 0.3 s at its
boundaries, except into the first frame, out of the last, and between beats
whose overlays are the same (``fade_in`` / ``fade_out`` per beat to change
that).  ``overlays`` are timed by the video's clock instead (``from`` / ``to``
in seconds), for a chip that stays across beats or a line that comes in part
way through one; they are drawn over the beats' overlays.
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import html
import json
import math
import os
import pathlib
import re
import runpy
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]

WIDTH, HEIGHT, FPS = 1080, 1350, 30
FADE = 0.3                         # seconds an overlay takes to fade in or out
PREROLL = 10.0                     # seconds of smoke before frame 1: the free stream crosses in 4,
                                   # the slow wake behind and under a body fills in later
REPLAY_FPS = 8                     # saved fields a second, the viewer's own replay rate (index.html)
VIEWS = ("smoke", "wake", "vorticity")
#: the viewer's own starting camera (index.html, ``view``), looking at the box's centre
CAMERA = {"yaw": -0.52, "pitch": 0.34, "zoom": 1.0, "target": [0.5, 0.5, 0.5]}
CHROMIUM_ARGS = [
    "--use-angle=swiftshader",        # WebGL2 in software: no GPU on a build box
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
    "--force-color-profile=srgb",     # screenshots in plain sRGB, as ffmpeg assumes
    "--no-proxy-server",              # the UI is on localhost; never route it through a proxy
]
#: the fonts the overlays name, for measuring chart text (an estimate if they are missing)
FONT_FILES = {"label": "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
              "value": "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf"}
# urllib honours HTTP(S)_PROXY; the server is local
_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_PNG_END = b"\x00\x00\x00\x00IEND\xaeB`\x82"


# ---------------------------------------------------------------------------
# The look: one stylesheet for every overlay and card
# ---------------------------------------------------------------------------

#: Sizes are for a 1080 px wide frame seen on a phone: headlines 78 px, every
#: other line of text at least 38 px.  Text is dark ink on a soft white panel,
#: so it reads over any part of the flow.
STYLE = r"""
#rec-layer{position:fixed;inset:0;z-index:2147483600;pointer-events:none;overflow:hidden;
  --ink:#0f1f36;--ink2:#46597a;--accent:#2b62b0;--hot:#c8361f;--panel:rgba(255,255,255,.92);
  font:500 42px/1.3 Inter,system-ui,sans-serif;color:var(--ink);text-rendering:geometricPrecision;
  -webkit-font-smoothing:antialiased;font-feature-settings:"cv11","ss01"}
/* (no specificity, so the classes below can set their own margins) */
:where(#rec-layer *){box-sizing:border-box;margin:0}
#rec-layer .rec-beat{position:absolute;inset:0;display:none;opacity:0}
/* blocks: anchored to the top, the bottom or the middle of the frame */
.top,.bottom,.middle{position:absolute;left:60px;right:60px;display:flex;flex-direction:column;
  align-items:flex-start;gap:22px}
.top{top:64px}
.bottom{bottom:72px}
.middle{top:50%;transform:translateY(-50%)}
.center{align-items:center;text-align:center}
.end{align-items:flex-end;text-align:right}
.row{display:flex;flex-wrap:wrap;gap:22px;align-items:stretch}
/* the soft white backing */
.panel{background:var(--panel);border-radius:30px;padding:28px 38px 32px;
  box-shadow:0 18px 50px rgba(15,31,54,.16),0 2px 6px rgba(15,31,54,.08)}
.kicker{font:700 38px/1.1 Inter,sans-serif;letter-spacing:.07em;text-transform:uppercase;color:var(--accent)}
.headline{font:700 78px/1.05 "Inter Display",Inter,sans-serif;letter-spacing:-.025em;color:var(--ink);
  text-wrap:balance}
.kicker+.headline{margin-top:14px}
.caption{font:500 42px/1.3 Inter,sans-serif;color:var(--ink);text-wrap:pretty}
.caption b,.headline b{font-weight:800}
/* a number chip: label over a big value */
.chip{display:flex;flex-direction:column;gap:10px;padding:24px 36px 28px}
.chip .label{font:600 38px/1.15 Inter,sans-serif;color:var(--ink2)}
.chip .value{font:700 80px/1 "JetBrains Mono",monospace;letter-spacing:-.03em;color:var(--ink)}
.chip .value small{font:600 40px/1 "JetBrains Mono",monospace;letter-spacing:-.02em;color:var(--ink2);margin-left:22px}
/* a full-frame card, in place of the 3D view */
.card{position:absolute;inset:0;display:flex;flex-direction:column;justify-content:center;gap:34px;
  padding:110px 84px;background:radial-gradient(130% 85% at 50% 0%,#fff 0%,#eef3f9 58%,#e1e8f2 100%)}
.card.center{align-items:center;text-align:center}
.brand{font:800 210px/.9 "Inter Display",Inter,sans-serif;letter-spacing:-.045em;color:var(--ink)}
.tagline{font:500 48px/1.25 Inter,sans-serif;color:var(--ink2)}
.repo{font:600 46px/1.2 "JetBrains Mono",monospace;color:var(--accent)}
.rule{width:132px;height:8px;border-radius:4px;background:var(--accent)}
.chart{width:100%}
.chart svg{display:block;width:100%;height:auto}
.mono{font-family:"JetBrains Mono",monospace}
.accent{color:var(--accent)}
.muted{color:var(--ink2)}
.hot{color:var(--hot)}
"""

#: Turns the page into a bare viewport: everything hidden but the 3D view,
#: which fills the window.
FULL_FRAME = """
html,body{overflow:hidden!important;background:#fff!important}
body *{visibility:hidden!important}
#tunnel{visibility:visible!important;position:fixed!important;left:0!important;top:0!important;
  width:100vw!important;height:100vh!important;z-index:2147483000!important;margin:0!important}
#rec-layer,#rec-layer *{visibility:visible!important}
"""

#: Run before the page's own scripts: a seeded Math.random, so the smoke's
#: source noise is the same in every recording of a run.
SEED_JS = r"""
(() => {
  let s = 0x2545f491;
  Math.random = () => {                       // mulberry32
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
})();
"""

#: The frame driver, installed when the page is paused.  requestAnimationFrame
#: only queues; pump() runs the queue once, at the time it is given -- one
#: animation frame per captured frame.
DRIVER_JS = r"""
() => {
  if(window.__rec) return;
  const queue = new Map();
  let next = 1;
  window.requestAnimationFrame = cb => { const id = next++; queue.set(id, cb); return id; };
  window.cancelAnimationFrame = id => { queue.delete(id); };
  const cv = document.getElementById("tunnel"), gl = cv.getContext("webgl2");
  const rec = window.__rec = {
    lost: false,
    pump(t){
      const due = [...queue.values()]; queue.clear();
      for(const cb of due) cb(t);
      return due.length;
    },
    pending(){ return queue.size; },
    // the overlays, one layer each, shown by frame()
    layers(htmls, css){
      const st = document.createElement("style"); st.textContent = css; document.head.appendChild(st);
      const host = document.createElement("div"); host.id = "rec-layer";
      host.innerHTML = htmls.map(h => `<section class="rec-beat">${h}</section>`).join("");
      document.body.appendChild(host);
      this.beats = [...host.children];
    },
    view(q){
      // the smoke is coloured by the volume last uploaded, which after the
      // vorticity view is the vorticity: pass through the wake on the way
      if(q === "smoke" && tunnel.quantity() === "vorticity") tunnel.setQuantity("wake");
      tunnel.setQuantity(q);
    },
    // how many fields the run saved for the wake and vorticity replays
    replayFrames(){
      const q = tunnel.quantity();
      this.view("wake");
      const n = document.getElementById("replayBox").hidden ? 0 : +document.getElementById("replayPos").max + 1;
      this.view(q);
      return n;
    },
    frame(f){
      if(f.view && f.view !== tunnel.quantity()) this.view(f.view);
      this.beats.forEach((s, i) => {
        const a = f.layers[i] || 0;
        s.style.display = a > 0 ? "block" : "none";
        s.style.opacity = a.toFixed(4);
      });
      if(f.camera) tunnel.camera(f.camera);
      if(f.replay !== null && f.replay !== undefined && tunnel.quantity() !== "smoke"){
        // the replay, paused where the timeline says (the scrubber's own input)
        const r = document.getElementById("replayPos");
        r.value = f.replay;
        r.dispatchEvent(new Event("input"));
      }
      const drawn = f.pump ? this.pump(f.t) : 0;
      return {drawn, lost: this.lost || gl.isContextLost(), size: [cv.width, cv.height]};
    },
    // the picture just drawn, as 64 x 80 grey levels (read in the task that drew it)
    probe(){
      const c = document.createElement("canvas"); c.width = 64; c.height = 80;
      const g = c.getContext("2d", {willReadFrequently: true});
      g.drawImage(cv, 0, 0, c.width, c.height);
      const d = g.getImageData(0, 0, c.width, c.height).data, out = [];
      for(let i = 0; i < d.length; i += 4) out.push((3 * d[i] + 6 * d[i + 1] + d[i + 2]) / 10);
      return out;
    },
  };
  cv.addEventListener("webglcontextlost", () => { rec.lost = true; });
}
"""


def _text_width(text: str, kind: str, size: int) -> float:
    """Width in px of chart text, measured in its font (estimated if the font is not installed)."""
    try:
        from PIL import ImageFont
        return ImageFont.truetype(FONT_FILES[kind], size).getlength(text)
    except (ImportError, OSError):
        return len(text) * size * (0.6 if kind == "value" else 0.58)


def bar_chart(rows, *, width: int = 912, bar: int = 60, gap: int = 54, unit: str = "",
              max_value: Optional[float] = None) -> str:
    """
    A horizontal bar chart as inline SVG, for a card beat.

    ``rows`` is ``(label, value, text, highlight)`` for each bar: the label
    goes above the bar, ``text`` (the value as shown, e.g. "5-7x") at its end,
    and a highlighted bar is drawn in the accent colour, the rest in grey.
    The bars leave room for the longest ``text``; a label or text too long
    for the chart is an error rather than clipped.  912 px is the width of a
    card's content.
    """
    rows = [tuple(r) for r in rows]
    top = max_value or max(float(r[1]) for r in rows) or 1.0
    shown = [f"{r[2]}{unit}" for r in rows]
    room = width - 22 - 8 - max(_text_width(t, "value", 42) for t in shown)
    if room < 0.4 * width:
        raise ValueError(f"bar text {max(shown, key=len)!r} leaves too little room for the bars; shorten it")
    for r in rows:
        if _text_width(str(r[0]), "label", 40) > width:
            raise ValueError(f"bar label {r[0]!r} is wider than the chart ({width} px); shorten it")
    label_h, lane = 52, 0
    out = []
    for (label, value, _, hi), text in zip(rows, shown):
        label, text = html.escape(str(label)), html.escape(text)
        y = lane + label_h
        w = max(8.0, room * float(value) / top)
        colour = "#2b62b0" if hi else "#a9b8cc"
        out.append(f'<text x="0" y="{lane + 40}" font-family="Inter" font-weight="600" font-size="40" '
                   f'fill="#0f1f36">{label}</text>'
                   f'<rect x="0" y="{y}" width="{w:.1f}" height="{bar}" rx="12" fill="{colour}"/>'
                   f'<text x="{w + 22:.1f}" y="{y + bar / 2 + 15}" font-family="JetBrains Mono" '
                   f'font-weight="700" font-size="42" fill="{"#2b62b0" if hi else "#46597a"}">'
                   f'{text}</text>')
        lane = y + bar + gap
    height = lane - gap
    return (f'<div class="chart"><svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'xmlns="http://www.w3.org/2000/svg">{"".join(out)}</svg></div>')


# ---------------------------------------------------------------------------
# The built-in demo: the default sphere, three beats, 8 s
# ---------------------------------------------------------------------------

DEMO = {
    "case": {"mode": "3d", "shape": "sphere", "radius": 7, "nx": 96, "ny": 48, "nz": 48,
             "re": 100, "steps": 1500, "collision": "regularized"},
    "preroll": 6.0,
    "beats": [
        {"duration": 3.0, "view": "smoke",
         "camera": {"from": {"yaw": -0.70, "pitch": 0.30, "zoom": 2.0, "target": [0.44, 0.5, 0.5]},
                    "to": {"yaw": -0.52, "zoom": 2.2}},
         "overlay": '<div class="top"><div class="panel">'
                    '<div class="kicker">Aero · lattice Boltzmann</div>'
                    '<h1 class="headline">Smoke past a sphere at Re&nbsp;{{re:.0f}}</h1></div></div>'},
        {"duration": 3.0, "view": "wake", "replay": [0.12, 1.0],
         "camera": {"to": {"yaw": 0.40, "pitch": 0.42}},
         "overlay": '<div class="bottom">'
                    '<div class="panel chip"><span class="label">Drag coefficient, C<sub>d</sub></span>'
                    '<span class="value">{{cd:.3f}}<small>±&#8202;{{cd_sem95:.3f}}</small></span></div>'
                    '<div class="panel caption">The wake forming, replayed over the run</div></div>'},
        {"duration": 2.0, "view": None,
         "overlay": '<div class="card center"><div class="brand">Aero</div><div class="rule"></div>'
                    '<div class="tagline">A wind tunnel written from scratch</div>'
                    '<div class="repo">{{repo}}</div></div>'},
    ],
}


# ---------------------------------------------------------------------------
# Storyboard
# ---------------------------------------------------------------------------

def load_storyboard(path: Optional[str]) -> Tuple[Dict[str, Any], pathlib.Path]:
    """The storyboard, checked, and the folder its relative paths are from."""
    if path is None:
        sb, base = copy.deepcopy(DEMO), pathlib.Path.cwd()
    else:
        p = pathlib.Path(path).resolve()
        if p.suffix.lower() == ".json":
            sb = json.loads(p.read_text())
        else:
            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # `import record_video` works
            sb = runpy.run_path(str(p), init_globals={"bar_chart": bar_chart}).get("STORYBOARD")
            if sb is None:
                raise SystemExit(f"{p}: defines no STORYBOARD")
        sb, base = copy.deepcopy(sb), p.parent
    if not sb.get("beats"):
        raise SystemExit("the storyboard has no beats")
    shown = "smoke"
    for i, b in enumerate(sb["beats"]):
        if float(b.get("duration", 0)) <= 0:
            raise SystemExit(f"beat {i + 1}: needs a duration in seconds")
        if "view" not in b:                   # left out: the view goes on as it was
            b["view"] = shown
        if b["view"] not in VIEWS + (None, "none", "card"):
            raise SystemExit(f"beat {i + 1}: view must be one of {', '.join(VIEWS)} or null, not {b['view']!r}")
        r = b.get("replay")
        if r is not None:
            if b["view"] not in ("wake", "vorticity"):
                raise SystemExit(f"beat {i + 1}: replay is for wake and vorticity beats, not {b['view'] or 'a card'}")
            if not _replay_ok(r):
                raise SystemExit(f"beat {i + 1}: replay must be 'start', 'last', a fraction 0-1 or [from, to], "
                                 f"not {r!r}")
        shown = shown if is_card(b) else b["view"]
    total = sum(float(b["duration"]) for b in sb["beats"])
    for i, o in enumerate(sb.get("overlays") or []):
        a, z = float(o.get("from", 0.0)), float(o.get("to", total))
        if not isinstance(o.get("overlay"), str) or not 0 <= a < z or a >= total:
            raise SystemExit(f"overlay {i + 1}: needs an 'overlay' (HTML) and 0 <= from < to, within the "
                             f"video's {total:g} s")
    for k, v in (sb.get("values") or {}).items():
        if isinstance(v, dict) and "bar_chart" in v:
            try:
                sb["values"][k] = bar_chart(**v["bar_chart"])
            except (TypeError, ValueError) as exc:
                raise SystemExit(f"values.{k}: {exc}")
    return sb, base


def _replay_ok(r) -> bool:
    frac = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1
    return r in ("start", "last") or frac(r) or (isinstance(r, (list, tuple)) and len(r) == 2
                                                 and all(frac(x) for x in r))


def is_card(beat: Dict[str, Any]) -> bool:
    return beat.get("view") in (None, "none", "card")


def overlay_texts(sb: Dict[str, Any]) -> List[Tuple[str, str]]:
    """(where, html) of every overlay: the beats' in order, then the timed ones."""
    return ([(f"beat {i + 1}", b.get("overlay") or "") for i, b in enumerate(sb["beats"])]
            + [(f"overlay {i + 1}", o["overlay"]) for i, o in enumerate(sb.get("overlays") or [])])


_FIELD = re.compile(r"\{\{\s*(\w+)\s*(?::([^}]*))?\}\}")
#: what run_values() adds to the case's own properties, each with a sample of
#: its type, so formats are checked before the run ({{grid:.1f}} fails: grid is text)
RUN_KEYS: Dict[str, Any] = {
    **dict.fromkeys(("label", "backend", "grid", "note", "repo"), "text"),
    **dict.fromkeys(("cells", "solid_cells", "steps_run"), 1),
    "cd_stationary": True,
    **dict.fromkeys(("omega", "nu", "tau", "ref_area", "cd", "cd_std", "cd_sem95", "cd_n_eff",
                     "cl", "cl_std", "cl_sem95", "downforce", "downforce_sem95", "free_air_cd", "elapsed", "minutes"), 1.0),
}


def fmt(v: Any, spec: Optional[str]) -> str:
    """A value as an overlay shows it: ``spec`` is a Python format, and numbers given as text count."""
    if not spec:
        return str(v)
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            pass
    return format(v, spec)


def check_overlays(sb: Dict[str, Any], case: Dict[str, Any]) -> None:
    """Every {{field}} an overlay asks for exists and formats, checked before a long run, not after it."""
    known = {**RUN_KEYS, **case, **(sb.get("values") or {})}
    for where, text in overlay_texts(sb):
        for m in _FIELD.finditer(text):
            name, spec = m.group(1), m.group(2)
            if name not in known:
                raise SystemExit(f"{where}: overlay asks for {{{{{name}}}}}; a run has: {', '.join(sorted(known))} "
                                 f"(a number of your own goes in the storyboard's values)")
            try:
                fmt(known[name], spec)
            except (ValueError, TypeError) as exc:
                raise SystemExit(f"{where}: {{{{{name}:{spec}}}}}: {exc}")


def fill(text: str, values: Dict[str, Any], where: str) -> str:
    """``{{name}}`` and ``{{name:.3f}}`` in an overlay, from the run's numbers; a missing one is an error."""
    def one(m):
        name, spec = m.group(1), m.group(2)
        if values.get(name) is None:
            raise SystemExit(f"{where}: the run gave no value for {{{{{name}}}}}, so nothing was captured; "
                             f"its numbers are in the _run.json")
        try:
            return fmt(values[name], spec)
        except (ValueError, TypeError) as exc:
            raise SystemExit(f"{where}: {{{{{name}:{spec}}}}} with {values[name]!r}: {exc}")
    return _FIELD.sub(one, text)


def repo_name() -> str:
    """"github.com/owner/name" from the checkout's origin, for the end card; "" unless it names a public host."""
    try:
        url = subprocess.run(["git", "-C", str(ROOT), "remote", "get-url", "origin"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    # https://host/owner/name(.git) or git@host:owner/name(.git); never any user:token@
    m = re.match(r"^(?:[a-z+]+://)?(?:[^@/]+@)?([^/:]+)(?::\d+)?[:/](.+?)(?:\.git)?/?$", url)
    if not m:
        return ""
    host = m.group(1).lower()
    # a proxy or a mirror (an address, localhost, a bare name) says nothing about where the repo lives
    if "." not in host or re.fullmatch(r"[\d.]+", host) or host.endswith(".local"):
        return ""
    return f"{host}/{m.group(2)}"


def run_values(status: Dict[str, Any], extra: Dict[str, Any], repo: str) -> Dict[str, Any]:
    """Every number an overlay can show: the case, the setup, the coefficients."""
    res = status.get("result") or {}
    v: Dict[str, Any] = dict(status.get("params") or {})
    setup = res.get("setup") or {}
    v.update({k: setup.get(k) for k in ("label", "omega", "nu", "tau", "cells", "solid_cells", "ref_area", "backend")})
    if setup.get("grid"):
        v["grid"] = " × ".join(str(n) for n in reversed(setup["grid"]))     # nx × ny × nz
    coef = res.get("coefficients") or {}
    v.update({k: x for k, x in coef.items() if not isinstance(x, (dict, list))})
    if coef.get("cl") is not None:
        v["downforce"] = -coef["cl"]                       # Cl is up (+y); downforce pushes down
        v.setdefault("downforce_sem95", coef.get("cl_sem95"))
    v["free_air_cd"] = (res.get("free_air") or {}).get("cd")
    v["steps_run"] = res.get("steps_run")
    v["elapsed"] = status.get("elapsed")                   # seconds
    v["minutes"] = v["elapsed"] / 60.0 if v["elapsed"] is not None else None
    v["repo"] = repo
    v.update(extra or {})
    return v


# ---------------------------------------------------------------------------
# Timeline: what every frame shows
# ---------------------------------------------------------------------------

EASES = {
    "linear": lambda u: u,
    "inout": lambda u: 0.5 - 0.5 * math.cos(math.pi * u),
    "in": lambda u: 1.0 - math.cos(0.5 * math.pi * u),
    "out": lambda u: math.sin(0.5 * math.pi * u),
}


def _camera(c: Dict[str, Any]) -> Dict[str, Any]:
    bad = set(c) - {"yaw", "pitch", "zoom", "target"}
    if bad:
        raise SystemExit(f"camera keys are yaw, pitch, zoom and target, not {', '.join(sorted(bad))}")
    return c


def camera_path(beat: Dict[str, Any], current: Dict[str, Any]):
    """(start, end, ease) of a beat's camera; what it leaves out carries over."""
    cam = beat.get("camera")
    if not cam:
        return current, current, "linear"
    if "from" in cam or "to" in cam:
        a = {**current, **_camera(cam.get("from") or {})}
        b = {**a, **_camera(cam.get("to") or {})}
        ease = cam.get("ease", "inout")
        if ease not in EASES:
            raise SystemExit(f"camera ease must be one of {', '.join(EASES)}, not {ease!r}")
        return a, b, ease
    a = {**current, **_camera(cam)}
    return a, a, "linear"


def camera_at(a: Dict[str, Any], b: Dict[str, Any], u: float) -> Dict[str, Any]:
    """Between two cameras; zoom moves geometrically, so a push-in feels even."""
    lerp = lambda x, y: x + (y - x) * u
    return {"yaw": lerp(a["yaw"], b["yaw"]), "pitch": lerp(a["pitch"], b["pitch"]),
            "zoom": a["zoom"] * (b["zoom"] / a["zoom"]) ** u,
            "target": [lerp(x, y) for x, y in zip(a["target"], b["target"])]}


def replay_at(beat: Dict[str, Any], i: int, n: int, saved: int, fps: int) -> Optional[float]:
    """Which saved field frame ``i`` of ``n`` in a beat shows (fractional: a crossfade); None for smoke."""
    if beat.get("view") not in ("wake", "vorticity") or saved < 2:
        return None
    last, r = saved - 1, beat.get("replay")
    if r in (None, "last"):
        return float(last)
    if isinstance(r, (list, tuple)):
        u = i / (n - 1) if n > 1 else 1.0
        return last * (r[0] + (r[1] - r[0]) * u)
    start = 0.0 if r == "start" else last * float(r)
    return min(start + REPLAY_FPS * i / fps, float(last))


def smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _alpha(i: int, n: int, fin: float, fout: float) -> float:
    """An overlay's opacity on frame ``i`` of its ``n``, fading in and out over ``fin`` / ``fout`` frames."""
    return smooth(min(1.0, (i + 1) / fin if fin else 1.0, (n - i) / fout if fout else 1.0))


def timeline(beats: List[Dict[str, Any]], fps: int, overlays: Sequence[Dict[str, Any]] = (),
             saved: int = 0) -> List[Dict[str, Any]]:
    """
    One entry a frame: the overlay opacities (the beats', then the timed
    overlays'), the camera, the view on screen and where its replay is
    (``saved`` is how many fields the run saved).  Under a card the 3D view
    holds the beat before it, and switches to the beat after it as the card
    fades out, so the card lifts off the next shot rather than the last one.
    """
    paths, current = [], dict(CAMERA)
    for b in beats:
        a, z, ease = camera_path(b, current) if not is_card(b) else (current, current, "linear")
        paths.append((a, z, ease))
        current = z
    counts = [max(1, round(float(b["duration"]) * fps)) for b in beats]
    total, last = sum(counts), len(beats) - 1
    text = [b.get("overlay") or "" for b in beats]
    timed = []
    for o in overlays:
        j0 = round(float(o.get("from", 0.0)) * fps)
        j1 = min(round(float(o.get("to", total / fps)) * fps), total)
        timed.append((j0, j1, float(o.get("fade_in", 0.0 if j0 == 0 else FADE)) * fps,
                      float(o.get("fade_out", 0.0 if j1 >= total else FADE)) * fps))
    frames = []
    for k, b in enumerate(beats):
        n = counts[k]
        # no fade into the first frame, out of the last, or between beats whose overlays are the same
        fin = float(b.get("fade_in", 0.0 if k == 0 or text[k] == text[k - 1] else FADE)) * fps
        fout = float(b.get("fade_out", 0.0 if k == last or text[k] == text[k + 1] else FADE)) * fps
        # card to card: the next card fades in over this one, which stays whole
        # beneath it, rather than one fading out before the other fades in and
        # the 3D view flashing through between them
        onto = k > 0 and is_card(b) and is_card(beats[k - 1]) and fin > 0
        if k < last and is_card(b) and is_card(beats[k + 1]) and "fade_out" not in b:
            fout = 0.0
        prev3d = next((j for j in range(k - 1, -1, -1) if not is_card(beats[j])), None)
        next3d = next((j for j in range(k + 1, len(beats)) if not is_card(beats[j])), None)
        for i in range(n):
            j = len(frames)
            layers = [0.0] * len(beats) + [_alpha(j - j0, j1 - j0, fi, fo) if j0 <= j < j1 else 0.0
                                           for j0, j1, fi, fo in timed]
            layers[k] = _alpha(i, n, fin, fout)
            if onto and layers[k] < 1.0:
                layers[k - 1] = 1.0
            if not is_card(b):
                s, z, ease = paths[k]
                scene, cam, rp = k, camera_at(s, z, EASES[ease](i / n)), replay_at(b, i, n, saved, fps)
            elif next3d is not None and (prev3d is None or (fout and i >= n - fout)):
                scene, cam = next3d, paths[next3d][0]
                rp = replay_at(beats[next3d], 0, counts[next3d], saved, fps)
            elif prev3d is not None:
                scene, cam = prev3d, paths[prev3d][1]
                rp = replay_at(beats[prev3d], counts[prev3d] - 1, counts[prev3d], saved, fps)
            else:
                scene, cam, rp = None, CAMERA, None
            # a card that covers the frame needs no 3D drawn under it
            frames.append({"beat": k, "i": i, "layers": layers, "scene": scene, "camera": cam,
                           "view": beats[scene]["view"] if scene is not None else None, "replay": rp,
                           "pump": not (is_card(b) and max(layers[k], layers[k - 1] if onto else 0.0) >= 1.0)})
    return frames


def check_replays(beats: List[Dict[str, Any]], saved: int, fps: int) -> None:
    """Say where a beat's replay would show something other than the flow being formed."""
    for k, b in enumerate(beats):
        if b.get("view") not in ("wake", "vorticity") or saved < 2:
            continue
        n = max(1, round(float(b["duration"]) * fps))
        first, end = replay_at(b, 0, n, saved, fps), replay_at(b, n - 1, n, saved, fps)
        if first < 1.0 and end > first:
            print(f"  note: beat {k + 1} starts its replay before the first field after step 0, on an "
                  f"empty tunnel; start at {1.0 / (saved - 1):.3f} or later to skip it")
        r = b.get("replay")
        if r is not None and not isinstance(r, (list, tuple)) and r != "last":
            reach = (saved - 1 - first) / REPLAY_FPS
            if float(b["duration"]) - reach > 0.5:
                print(f"  note: beat {k + 1}'s replay reaches the run's last field {reach:.1f} s in and holds "
                      f"it for {float(b['duration']) - reach:.1f} s ({saved} fields, {REPLAY_FPS} a second); "
                      f"[from, to] spreads it over the beat")


# ---------------------------------------------------------------------------
# The server and the browser
# ---------------------------------------------------------------------------

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_get(url: str, timeout: float = 30.0) -> bytes:
    with _HTTP.open(url, timeout=timeout) as r:
        return r.read()


def http_json(url: str, timeout: float = 30.0) -> Dict[str, Any]:
    return json.loads(http_get(url, timeout))


#: the web UI this script started, for the signal handler
_SERVER: Optional[subprocess.Popen] = None


def start_server(port: int, log_path: pathlib.Path) -> subprocess.Popen:
    """webui.py on ``port``, its output to ``log_path``; returns once it answers."""
    global _SERVER
    with open(log_path, "w") as log:              # the server keeps its own copy of the handle
        proc = _SERVER = subprocess.Popen([sys.executable, "-u", str(ROOT / "webui.py"), "--port", str(port),
                                           "--no-open"], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            raise SystemExit(f"the web UI exited (code {proc.returncode}); see {log_path}")
        try:
            http_json(f"http://127.0.0.1:{port}/api/schema", timeout=2)
            return proc
        except OSError:
            if time.time() - t0 > 180:
                stop_server(proc)
                raise SystemExit(f"the web UI did not answer within 3 minutes; see {log_path}")
            time.sleep(0.5)


def stop_server(proc: subprocess.Popen) -> None:
    """Stop the server this script started -- by its own handle, nothing else."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def _on_signal(signum, _frame) -> None:
    """SIGTERM or SIGHUP: stop the web UI (and any run in it) at once, then unwind as Ctrl-C does."""
    signal.signal(signum, signal.SIG_IGN)
    if _SERVER is not None and _SERVER.poll() is None:
        _SERVER.terminate()                       # waited for by the finally that stops it
    raise SystemExit(128 + signum)


def chromium_path(pw, given: Optional[str]) -> Optional[str]:
    """Playwright's own Chromium if it is installed, else the newest under PLAYWRIGHT_BROWSERS_PATH."""
    if given:
        return given
    if os.path.exists(pw.chromium.executable_path):
        return None
    base = os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or os.path.expanduser("~/.cache/ms-playwright")
    found = sorted(glob.glob(os.path.join(base, "chromium-*", "chrome-linux*", "chrome")))
    return found[-1] if found else None


def setup_case(page, case: Dict[str, Any], base: pathlib.Path) -> None:
    """Fill the property grid as a user would, uploading the STL if there is one."""
    case = dict(case)
    stl = case.pop("stl", None)
    js_set = """([id, v]) => {
      const el = document.querySelector(`#props [id="${id}"]`);
      if(!el) return false;
      if(el.type === "checkbox") el.checked = !!v; else el.value = String(v);
      el.dispatchEvent(new Event("input", {bubbles: true}));
      el.dispatchEvent(new Event("change", {bubbles: true}));
      return true;
    }"""
    # mode and shape first: they rebuild the rows below them
    for key in ("mode", "shape"):
        if key in case:
            page.evaluate(js_set, [key, case[key]])
    if stl:
        path = next((c for c in (base / stl, pathlib.Path.cwd() / stl, ROOT / stl) if c.is_file()), None)
        if path is None:
            raise SystemExit(f"STL not found: {stl}")
        page.set_input_files("#stlFile", str(path))
        t0 = time.time()
        while not page.evaluate("() => !!(document.getElementById('mesh_id') || {}).value"):
            err = page.evaluate("() => { const e = document.getElementById('stlName'); "
                                "return e && e.classList.contains('err') ? e.textContent : ''; }")
            if err:
                raise SystemExit(f"STL upload failed: {err}")
            if time.time() - t0 > 120:
                raise SystemExit("STL upload: no answer within 2 minutes")
            time.sleep(0.2)
        print(f"  uploaded {path.name}")
    missing = [k for k in case if k not in ("mode", "shape") and not page.evaluate(js_set, [k, case[k]])]
    if missing:
        ids = page.evaluate("() => [...document.querySelectorAll('#props input, #props select')].map(e => e.id)")
        raise SystemExit(f"no such case properties: {', '.join(missing)}; the grid has: {', '.join(i for i in ids if i)}")
    got = page.evaluate("params()")
    for k, v in case.items():
        want = ("true" if v else "false") if isinstance(v, bool) else str(v)
        have = str(got.get(k)).lower() if isinstance(got.get(k), bool) else str(got.get(k))
        if have != want and not _same_number(have, want):
            raise SystemExit(f"case property {k}: set {want!r} but the form holds {have!r} (not one of its options?)")


def _same_number(a: str, b: str) -> bool:
    try:
        return math.isclose(float(a), float(b))
    except ValueError:
        return False


def run_case(page, url: str) -> Dict[str, Any]:
    """Press Run and wait for the run to finish, printing progress.  No time limit."""
    page.evaluate("document.getElementById('runBtn').click()")
    t0 = time.time()
    while not page.evaluate("() => jobId"):
        if time.time() - t0 > 60:
            raise SystemExit("the run did not start")
        time.sleep(0.2)
    job = page.evaluate("() => jobId")
    print(f"  run {job} started")
    last_pct, last_print, last_elapsed, misses = -100.0, 0.0, None, 0
    while True:
        try:
            st = http_json(f"{url}/api/status?id={job}")
            misses = 0
        except OSError as exc:
            misses += 1
            if misses > 10:
                raise SystemExit(f"lost contact with the web UI: {exc}")
            time.sleep(3.0)
            continue
        pct = 100.0 * st["step"] / st["total"] if st.get("total") else 0.0
        now = time.time()
        if st["state"] == "running" and (pct - last_pct >= 5 or now - last_print >= 30):
            left = st["elapsed"] * (st["total"] - st["step"]) / st["step"] if st.get("step") else None
            print(f"  {pct:3.0f}%  {st.get('message') or st['state']}  ·  {st['elapsed']:.0f} s"
                  + (f", about {left:.0f} s to go" if left is not None else ""), flush=True)
            last_pct, last_print = pct, now
        if st["state"] in ("error", "stopped"):
            raise SystemExit(f"the run {st['state']}: {st.get('error') or st.get('message')}")
        if st["state"] == "done":
            # the coefficients and the last field land just after "done": the
            # job is finished when its clock stops
            if st["elapsed"] == last_elapsed:
                print(f"  done in {st['elapsed']:.0f} s")
                return st
            last_elapsed = st["elapsed"]
            time.sleep(1.0)
            continue
        time.sleep(2.0)


def load_run(page, st: Dict[str, Any]) -> None:
    """Bring the page up to date with the finished run: its body, last field and replay frames."""
    # Editing the form queued a preview of the body (debounced on the page's
    # clock, which has been paused since): it would fire once the recording
    # runs the clock, find no run going and reset the view to the bare body.
    page.evaluate("""async () => {
      clearTimeout(previewTimer); clearTimeout(preflightTimer); previewSeq++; preflightSeq++;
      await tick();
    }""")
    ok = page.evaluate("""(st) => geomLoaded && fieldStamp === st.field_step
                          && tunnel.replayLast() === st.frame_step && poll === null""", st)
    if not ok:
        raise SystemExit("the page did not load the finished run's field")


class Clock:
    """
    The page's time, in captured frames.  The clock is paused; ``step``
    moves it on by one frame and returns the time to hand that frame's
    animation callbacks.  Playwright's clock counts whole milliseconds, so
    timers run to the nearest one, but frame times are exact and count from
    a fixed origin: every step is the same length, and two recordings of
    one run hand the viewer the very same times.
    """

    ORIGIN = 2.0 ** 20                        # ms; any fixed time will do

    def __init__(self, page, fps: int):
        self.page, self.fps = page, fps
        self.n = 0                            # frames stepped
        self.ran = 0                          # ms the page's clock has run, whole

    @property
    def now(self) -> float:
        return self.ORIGIN + self.n * 1000.0 / self.fps

    def step(self) -> float:
        self.n += 1
        target = round(self.n * 1000.0 / self.fps)
        if target > self.ran:
            self.page.clock.run_for(target - self.ran)
            self.ran = target
        return self.now


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def open_page(browser, url: str, errors: List[str]):
    """The UI in a 1080 x 1350 window, on Playwright's clock, paused once it is up."""
    page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
    # A frame can take many seconds to draw in software (more on a big
    # tunnel): never give up on one.  Steps that can hang have their own limits.
    page.set_default_timeout(0)
    page.on("pageerror", lambda e: (errors.append(str(e)), print(f"  [page error] {e}")))
    page.add_init_script(SEED_JS)
    # the virtual clock goes in before the page loads, so it owns every timer
    page.clock.install()
    page.goto(url, timeout=120_000)
    t0 = time.time()
    while not page.evaluate("() => typeof schema !== 'undefined' && !!schema "
                            "&& document.getElementById('shape').options.length > 0"):
        if time.time() - t0 > 60:
            raise SystemExit("the page did not start")
        time.sleep(0.2)
    if not page.evaluate("() => !!document.getElementById('tunnel').getContext('webgl2')"):
        raise SystemExit("this Chromium has no WebGL2: the 3D view fell back to a 2D slice")
    # Pause the page's time: from here nothing animates or polls on its own,
    # so a run has the CPU to itself.  The clock runs on meanwhile, so it is
    # paused a little ahead of now (further on a busy machine).
    for ahead in (0.5, 2.0, 10.0):
        try:
            page.clock.pause_at(page.evaluate("Date.now()") / 1000.0 + ahead)
            break
        except Exception as exc:
            if "to the past" not in str(exc) or ahead == 10.0:
                raise
    page.evaluate(DRIVER_JS)
    # Playwright's clock fakes requestAnimationFrame too: a frame the viewer
    # asked for before the driver went in waits on it, and would fire at the
    # page's time, not the recording's, at some point in the recording.  Let
    # it fire now, while there is nothing to draw.
    page.clock.run_for(100)
    return page


def frames_on_disk(frames_dir: pathlib.Path) -> Dict[int, pathlib.Path]:
    """The frames already captured and whole (a PNG ends with its IEND chunk), by index."""
    out = {}
    for p in frames_dir.glob("f*.png"):
        try:
            with open(p, "rb") as fh:
                fh.seek(-len(_PNG_END), os.SEEK_END)
                whole = fh.read() == _PNG_END
        except OSError:
            whole = False
        if whole and p.stem[1:].isdigit():
            out[int(p.stem[1:])] = p
    return out


def play(page, sb: Dict[str, Any], overlays: List[str], frames_dir: pathlib.Path, fps: int,
         stills: bool, resume: bool, errors: List[str]) -> Dict[str, Any]:
    """Capture the storyboard on a page holding a finished run; returns timings."""
    beats = sb["beats"]
    saved = page.evaluate("__rec.replayFrames()")
    if any(b.get("view") in ("wake", "vorticity") for b in beats):
        print(f"  the run saved {saved} fields for the replay" + ("" if saved >= 2 else
              ": the wake and vorticity beats show its last field"))
        check_replays(beats, saved, fps)
    frames = timeline(beats, fps, sb.get("overlays") or [], saved)
    page.evaluate("([htmls, css]) => __rec.layers(htmls, css)", [overlays, STYLE + FULL_FRAME])
    clock = Clock(page, fps)
    errors.clear()                            # from here a page error stops the recording

    # Pre-roll: run the smoke on at a tenth of the size (cheap to draw), so
    # frame 1 shows the flow formed.  Two looks at the picture, a second
    # apart, check that the smoke is drawn and moving.
    preroll = float(sb.get("preroll", PREROLL))
    if not page.evaluate("tunnel.renderScale(0.1); __rec.view('smoke'); __rec.pending()"):
        raise SystemExit("the viewer's next frame is not waiting on the recorder's driver")
    print(f"Pre-rolling {preroll:g} s of smoke")
    roll, looks = round(preroll * fps), []
    for k in range(roll):
        t = clock.step()
        if k in (roll - 1 - fps, roll - 1):
            looks.append(page.evaluate("t => [__rec.pump(t), __rec.probe()]", t))
        else:
            page.evaluate("t => __rec.pump(t)", t)
    if len(looks) == 2:
        change = sum(abs(a - b) for a, b in zip(looks[0][1], looks[1][1])) / len(looks[0][1])
        print(f"  the smoke changed by {change:.2f} grey levels a pixel in its last second")
        if not looks[1][0] or change < 0.05:
            raise SystemExit("the smoke is not moving: the viewer has no velocity field for this run, "
                             "or nothing was drawn")
    elif preroll > 0:
        print("  note: a pre-roll under a second is not checked for moving smoke")
    if errors:
        raise SystemExit(f"the page failed during the pre-roll: {errors[0]}")
    page.evaluate("tunnel.renderScale(1)")
    size = page.evaluate("[document.getElementById('tunnel').width, document.getElementById('tunnel').height]")
    if size != [WIDTH, HEIGHT]:
        raise SystemExit(f"the 3D view renders at {size[0]} x {size[1]}, not {WIDTH} x {HEIGHT}")

    keep = None
    if stills:
        keep = set()
        for k in range(len(beats)):
            idx = [j for j, f in enumerate(frames) if f["beat"] == k]
            keep |= {idx[0], idx[len(idx) // 2], idx[-1]}
    have = frames_on_disk(frames_dir) if resume else {}
    for old in frames_dir.glob(".f*.png.part"):      # left by a stop mid-write
        old.unlink()
    if not resume:
        for old in frames_dir.glob("f*.png"):
            old.unlink()
    elif have:
        print(f"Resuming: {sum(1 for j in have if j < len(frames))} of {len(frames)} frames are already "
              f"captured; stepping through them at a tenth of the size")
    print(f"Recording {len(frames)} frames ({len(frames) / fps:.1f} s at {fps} fps)"
          + (f", keeping {len(keep)} stills" if keep else ""))
    small, t_rec, spent = False, time.time(), {"3d": [0, 0.0], "card": [0, 0.0]}
    for j, f in enumerate(frames):
        t0 = time.time()
        t = clock.now if j == 0 else clock.step()
        capture = (keep is None or j in keep) and j not in have
        if small == capture:                   # frames not kept still step the flow, small
            small = not capture
            page.evaluate(f"tunnel.renderScale({0.1 if small else 1})")
        st = page.evaluate("f => __rec.frame(f)", {**f, "t": t})
        if st["lost"]:
            raise SystemExit(f"frame {j + 1}: the WebGL context was lost; the frames so far are kept "
                             f"(run again with --resume)")
        if errors:
            raise SystemExit(f"frame {j + 1}: the page failed ({errors[0]}); the frames so far are kept "
                             f"(run again with --resume)")
        if capture:
            if f["pump"] and st["size"] != [WIDTH, HEIGHT]:
                raise SystemExit(f"frame {j + 1}: the 3D view drew at {st['size'][0]} x {st['size'][1]}")
            png = page.screenshot(type="png", timeout=0)
            tmp = frames_dir / f".f{j:05d}.png.part"     # written whole or not at all
            tmp.write_bytes(png)
            os.replace(tmp, frames_dir / f"f{j:05d}.png")
            kind = spent["3d" if f["pump"] else "card"]
            kind[0] += 1
            kind[1] += time.time() - t0
        if (j + 1) % fps == 0 or j == len(frames) - 1:
            print(f"  frame {j + 1}/{len(frames)}  ·  {(time.time() - t_rec) / (j + 1):.2f} s a frame", flush=True)
    return {"captured": spent["3d"][0] + spent["card"][0], "frames": len(frames),
            "per_frame": (time.time() - t_rec) / max(len(frames), 1),
            "per_3d": spent["3d"][1] / spent["3d"][0] if spent["3d"][0] else None,
            "per_card": spent["card"][1] / spent["card"][0] if spent["card"][0] else None}


def _canon(x: Any) -> Any:
    """``x`` as it reads back from JSON, for comparing a storyboard with the one saved."""
    return json.loads(json.dumps(x, sort_keys=True, default=str))


def record(sb: Dict[str, Any], base: pathlib.Path, frames_dir: pathlib.Path, run_json: pathlib.Path,
           fps: int, stills: bool, resume: bool, chromium: Optional[str]) -> Dict[str, Any]:
    """Run the case in the UI and capture the storyboard; returns timings."""
    from playwright.sync_api import sync_playwright

    repo = ""
    if any(m.group(1) == "repo" for _, t in overlay_texts(sb) for m in _FIELD.finditer(t)) \
            and "repo" not in (sb.get("values") or {}):
        repo = repo_name()
        if not repo:
            raise SystemExit("an overlay shows {{repo}}, but the checkout's origin does not name a public "
                             "host: give it in the storyboard's values, e.g. \"repo\": \"github.com/owner/name\"")
    story = _canon({"fps": fps, "storyboard": sb})
    before = None
    if resume:
        try:
            before = json.loads(run_json.read_text())["capture"]
        except (OSError, ValueError, KeyError):
            raise SystemExit(f"--resume: {run_json} holds no capture to resume; record without --resume")
        if before.get("story") != story:
            raise SystemExit("--resume: the storyboard, case or fps changed since those frames were captured; "
                             "record afresh without --resume")

    port = free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = frames_dir.parent / f"{frames_dir.name}_server.log"
    print(f"Starting the web UI on port {port} (log: {log_path})")
    server = start_server(port, log_path)
    errors: List[str] = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=CHROMIUM_ARGS,
                                         executable_path=chromium_path(pw, chromium))
            try:
                page = open_page(browser, url, errors)
                print("Setting up the case")
                setup_case(page, sb.get("case") or DEMO["case"], base)
                check_overlays(sb, page.evaluate("params()"))
                st = run_case(page, url)
                load_run(page, st)
                values = run_values(st, sb.get("values") or {}, repo)
                blob = http_get(f"{url}/api/field?id={st['id']}", timeout=300)
                field = hashlib.sha256(blob).hexdigest()
                if before is None:            # the last field as the viewer got it, for checking claims later
                    run_json.with_name(run_json.name.replace("_run.json", "_field.bin")).write_bytes(blob)
                doc = {"params": st.get("params"), "elapsed_s": st.get("elapsed"), "result": st.get("result"),
                       "values": values}
                if before is None:            # the numbers, even if an overlay cannot show them
                    run_json.write_text(json.dumps(doc, indent=2, default=str))
                overlays = [fill(t, values, where) for where, t in overlay_texts(sb)]
                if before is not None and (before.get("field_sha256") != field or before.get("overlays") != overlays):
                    raise SystemExit("--resume: this run's field or numbers differ from the ones the frames on disk "
                                     "were drawn from; record afresh without --resume")
                doc["capture"] = {"field_sha256": field, "overlays": overlays,
                                  "frames": len(timeline(sb["beats"], fps)), "story": story}
                run_json.write_text(json.dumps(doc, indent=2, default=str))
                print("  " + ", ".join(f"{k} {values[k]}" for k in ("cd", "cl", "cd_sem95")
                                       if values.get(k) is not None))
                return play(page, sb, overlays, frames_dir, fps, stills, resume, errors)
            finally:
                browser.close()
    finally:
        stop_server(server)


def encode(frames_dir: pathlib.Path, out: pathlib.Path, fps: int) -> None:
    """H.264, yuv420p, BT.709 tagged (sRGB frames, as players expect for HD), streamable."""
    ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frames_dir / "f%05d.png"),
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-r", str(fps), "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)


def check_complete(frames_dir: pathlib.Path, run_json: pathlib.Path) -> None:
    """Before encoding frames already on disk: all of them are there, numbered from the first."""
    have = frames_on_disk(frames_dir)
    try:
        want = json.loads(run_json.read_text())["capture"]["frames"]
    except (OSError, ValueError, KeyError):
        want = max(have) + 1 if have else 0
    gone = [j for j in range(want) if j not in have]
    if not want or gone:
        raise SystemExit(f"{frames_dir}: {len(gone) if want else 'all'} of {want or '?'} frames are missing"
                         + (f" (the first is frame {gone[0] + 1})" if gone else "")
                         + "; finish the capture with --resume")


def contact_sheet(frames_dir: pathlib.Path, out: pathlib.Path, fps: int, every: Optional[float] = 1.0,
                  cols: int = 4, thumb: int = 270) -> None:
    """One frame a second (or every still), tiled with its time, for review."""
    from PIL import Image, ImageDraw, ImageFont

    files = sorted(frames_dir.glob("f*.png"))
    if not files:
        return
    if every:
        step = max(1, round(every * fps))
        idx = {int(p.stem[1:]) for p in files}
        last = max(idx)
        pick = [p for p in files if int(p.stem[1:]) % step == 0 or int(p.stem[1:]) == last]
    else:
        pick = files
    tw, th, pad, lab = thumb, round(thumb * HEIGHT / WIDTH), 12, 34
    rows = math.ceil(len(pick) / cols)
    sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + lab + pad) + pad), "#d9e1ec")
    try:
        font = ImageFont.truetype(FONT_FILES["label"], 20)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(sheet)
    for n, p in enumerate(pick):
        r, c = divmod(n, cols)
        x, y = pad + c * (tw + pad), pad + r * (th + lab + pad)
        with Image.open(p) as im:
            sheet.paste(im.convert("RGB").resize((tw, th), Image.LANCZOS), (x, y + lab))
        draw.text((x + 2, y + 6), f"{int(p.stem[1:]) / fps:5.2f} s  ·  frame {int(p.stem[1:]) + 1}",
                  fill="#0f1f36", font=font)
    sheet.save(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Record a 4:5 social video from Aero's 3D viewer.")
    ap.add_argument("storyboard", nargs="?", help="storyboard, .py (defining STORYBOARD) or .json; "
                                                  "the built-in sphere demo if left out")
    ap.add_argument("-o", "--out", help="the video (default: <storyboard>.mp4, or aero_demo.mp4)")
    ap.add_argument("--case", help="a JSON case (property-grid values, plus 'stl') in place of the storyboard's")
    ap.add_argument("--frames", help="folder for the frames (default: <out>_frames next to the video)")
    ap.add_argument("--fps", type=int, default=None, help=f"frames a second (default {FPS})")
    ap.add_argument("--preroll", type=float, default=None, help=f"seconds of smoke before frame 1 (default {PREROLL:g})")
    ap.add_argument("--stills", action="store_true",
                    help="capture only the first, middle and last frame of each beat, and make no video")
    ap.add_argument("--resume", action="store_true",
                    help="keep the frames already captured: run the case again, check it gives the same field "
                         "and numbers, and capture only the frames missing")
    ap.add_argument("--encode-only", action="store_true",
                    help="no run: encode the frames already captured (all of them must be there)")
    ap.add_argument("--chromium", help="the Chromium to use (default: Playwright's, or the newest installed)")
    args = ap.parse_args()

    sb, base = load_storyboard(args.storyboard)
    if args.case:
        sb["case"] = json.loads(pathlib.Path(args.case).read_text())
        base = pathlib.Path(args.case).resolve().parent
    if args.preroll is not None:
        sb["preroll"] = args.preroll
    fps = args.fps or int(sb.get("fps", FPS))
    stem = pathlib.Path(args.storyboard).stem if args.storyboard else "aero_demo"
    out = pathlib.Path(args.out or f"{stem}.mp4").resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = pathlib.Path(args.frames).resolve() if args.frames else out.with_name(out.stem + "_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    run_json = out.with_name(out.stem + "_run.json")
    sheet = out.with_name(out.stem + ("_stills.png" if args.stills else "_contact.png"))

    if args.encode_only:
        check_complete(frames_dir, run_json)
        contact_sheet(frames_dir, sheet, fps)
        encode(frames_dir, out, fps)
        print(f"Wrote {out}\nWrote {sheet}")
        return 0

    # a stop by PID unwinds like Ctrl-C, so the web UI and its run stop too
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGHUP, _on_signal)
    t0 = time.time()
    got = record(sb, base, frames_dir, run_json, fps, args.stills, args.resume, args.chromium)
    contact_sheet(frames_dir, sheet, fps, every=None if args.stills else 1.0)
    if not args.stills:
        check_complete(frames_dir, run_json)
        encode(frames_dir, out, fps)
        print(f"Wrote {out}")
    per = lambda s: f"{s:.2f} s" if s is not None else "none"
    print(f"Wrote {sheet}\n{got['captured']} frames captured: {per(got['per_3d'])} a frame of 3D view, "
          f"{per(got['per_card'])} a frame of a card, {got['per_frame']:.2f} s a frame overall; "
          f"{time.time() - t0:.0f} s in all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
