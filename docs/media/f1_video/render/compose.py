"""Composite the 3D frames with the galaxy-style text and graphics.

    python3 compose.py <out dir> [all | f1,f2,... | a-b] [--layout-only]
    python3 compose.py <render dir> [frames] --layers <dir> [--only 10_b1_headline,...]
    python3 compose.py <render dir> --cards <dir>

--layers: instead of frames/, write each 2D element group (LAYER_GROUPS below) as its own
        full-canvas 1080x1350 straight-alpha RGBA PNG sequence <dir>/<NN_name>/%04d.png (video frame
        numbers; a file only where the group draws something; colour is zeroed where alpha is 0).
        The pixels are exactly the ones the normal path draws for that group: the same draw calls,
        each on its group's canvas instead of the one shared canvas.  Stacking the groups in order
        over frames3d with straight-alpha "over" gives frames/ exactly while no two groups draw on
        the same pixel in a frame (the verifier checks this).  Nothing is written into <render dir>;
        with all frames, <dir>/../layers_2d.json is written (spans, element ids, command).
        --only renders just the named groups (their stale files in the processed frames are removed).
--cards: one still per group at full opacity and settled (its last fully-on frame, alpha 1, no
        settle offset), full canvas, <dir>/<NN_name>.png, plus <dir>/_guide_margins.png.

Reads   <out>/frames3d/%04d.png, <out>/meta/%04d.json, <out>/scene_info.json (from capture.mjs)
        ../numbers/text.json (every on-screen string, its box and frame window, the inset rectangle,
        the bars and Cp-legend layout), ../numbers/style.json (font, sizes, stroke, fades, settle),
        ../numbers/readout.json (B4), ../numbers/numbers.json, ../numbers/equation.png
Writes  <out>/frames/%04d.png and <out>/layout.json (every text/graphic box per frame, with its
        alpha), used by check_layout.py.

Style (copied from the galaxy LinkedIn cut via style.json): Inter Bold, pure white, 3 px black
stroke, no panels or boxes behind text, smoothstep fades.  Card rule: full opacity on the
element's 'full' frames, fade in over its 'fade_in' frames and out over its 'fade_out' frames.
Mode 'settle' (galaxy): alpha as the card, each word rises 12 px into place over 14 frames with a
2-frame stagger, starting on the card's first visible frame (review fix V12).  A card of more than 8
words staggers 14/(n-1) frames instead, so its last word starts 14 frames after the first and no
long card sits with a stepped baseline into its hold (fix3 VC-6; style.json
animation.settle.max_spread_frames_this_video; without that key: the plain 2-frame stagger).
The B4 lock pulse grows over 3 frames, then eases back over 9 (fix3 VC-5; it used to jump to its
full 14% in one frame; style.json animation.lock_pulse.ramp_in_frames_this_video, default 1 = the jump).
Words containing 'Cl' use Inter's cv05 (tailed l) so 'Cl' does not read 'CI' (fix V13).
Nothing here types a number: strings come from text.json / readout.json; the Cp legend has no
numbers (words only, colours from the renderer's scene_info.json cp_stops).  The one string this
file draws itself (the sparkline label) is read from ../edit/copy.json (b4.sparkline_label).
Element groups (copy.json "groups", resolved into text.json "groups"): a group that is off has no
elements in text.json and its graphics (tracer bar, readout parts, sparkline, progress bar, bars,
Cp bar, inset outline, colour-key chips) are not drawn; a 2D layer whose groups are all off is
"switched off": --layers removes its PNGs, --cards its card, and layers_2d.json marks it.
"""
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
VIDEO = HERE.parent
NUM = VIDEO / "numbers"
ASSETS = VIDEO / "assets"

STYLE = json.load(open(NUM / "style.json"))
TEXT = json.load(open(NUM / "text.json"))
READ = json.load(open(NUM / "readout.json"))
NUMS = json.load(open(NUM / "numbers.json"))
W, H = STYLE["canvas"]["width"], STYLE["canvas"]["height"]
TOTAL = STYLE["canvas"]["frames"]
FONT = STYLE["font"]["file"]
if not Path(FONT).is_file() and (NUM / "fonts" / Path(FONT).name).is_file():   # another machine: the copy in numbers/fonts/
    FONT = str(NUM / "fonts" / Path(FONT).name)
STROKE = int(STYLE["stroke"]["text_px"])
LEAD = float(STYLE["leading"]["block"])
M = int(STYLE["layout"]["margin"])
AIR_ABOVE_PX = 35        # fix5: 'Air' label box bottom above the arrow's projected midpoint (was 28; see air_label_offsets)
WHITE = tuple(STYLE["colors"]["text"])
BLACK = tuple(STYLE["colors"]["stroke"])
TRACK = tuple(STYLE["colors"]["timeline_track"])
TICK_UNLIT = tuple(STYLE["colors"]["tick_unlit"])
SUP_SCALE = float(STYLE["superscript"]["scale"])
SUP_RISE = float(STYLE["superscript"]["rise"])
SET = STYLE["animation"]["settle"]
SET_DELAY, SET_DUR, SET_RISE = int(SET["per_word_delay_frames"]), int(SET["duration_frames"]), float(SET["rise_px"])
SET_SPREAD = SET.get("max_spread_frames_this_video")      # None (older style.json): no cap, the plain stagger
PULSE = STYLE["animation"].get("lock_pulse", {})
PULSE_AMP, PULSE_DUR = float(PULSE.get("amplitude", 0.14)), float(PULSE.get("duration_frames", 9))
PULSE_RAMP = int(PULSE.get("ramp_in_frames_this_video", 1))   # 1 (older style.json): the one-frame jump
# fix3b TB-9: the words the final line adds at the lock ('(lift)') fade in over this many frames (1: at once, as before)
PULSE_WORDS = int(PULSE.get("new_words_fade_in_frames_this_video", 1))

# data colours, shared with car.html (scene_info.json overrides them when present)
SLOW = (0xff, 0x8a, 0x4c)
FAST = (0x5f, 0xd8, 0xff)
NEUTRAL = (0xdb, 0xe2, 0xec)
CP_STOPS = [(0.00, 0x8fe3ff), (0.20, 0x2f8ff0), (0.40, 0x363d48), (0.60, 0x363d48), (0.80, 0xf07a32), (1.00, 0xffd36b)]
BAR_COL = (0xf2, 0xf4, 0xf7)      # plain white-ish bars: no hue shared with the Cp map (fix N3)

# on-screen wording (../edit/copy.json); compute_numbers.py fills most of it into text.json/readout.json
sys.path.insert(0, str(VIDEO / "edit"))
try:
    import copytext                                                # noqa: E402
    COPY = copytext.load(VIDEO / "edit" / "copy.json")
except (ImportError, FileNotFoundError):                         # no edit/ folder: built-in label
    copytext, COPY = None, None


def copy_text(key, **local):
    """A copy.json entry filled with numbers.json displays (+ local values); used here and by compose_voxel.py."""
    return copytext.text(COPY, key, copytext.number_values(NUMS), **local)


SPARK_LABEL = copy_text("b4.sparkline_label") if COPY and "b4.sparkline_label" in COPY else "Cl"

# element groups (text.json 'groups', from copy.json): an older text.json without them = the video as posted
GROUPS = TEXT.get("groups")


def ON(group):
    """Is element group `group` on?  (text.json groups; without that section every group but the B5
    colour key, which the posted video did not have.)"""
    if GROUPS is None:
        return group != "b5.cp_key"
    return GROUPS[group]["enabled"]

# 2D layer groups for --layers / --cards (stacking order = list order; NN = order).  An id may end in
# '*' (prefix match).  Drawn ids that match nothing get their own layer '90_<id>' (with a warning).
LAYER_GROUPS = [
    ("10_b1_headline", ["b1.headline"]),
    ("11_b2_caption", ["b2.caption", "b2.compare"]),
    ("12_b2_air_label", ["b2.air_label"]),
    ("13_tracer_legend", ["legend.tracers", "legend.tracers.lo", "legend.tracers.hi", "legend.tracers.bar"]),
    ("14_b3_equation", ["b3.context", "b3.equation"]),
    ("15_b3_method", ["b3.method"]),
    ("16_b4_caption", ["b4.caption"]),
    ("17_b4_readout", ["b4.readout.line", "b4.readout.step", "b4.readout.note"]),
    ("18_b4_sparkline", ["b4.sparkline", "b4.sparkline.label"]),
    ("19_b4_progress", ["b4.timeline"]),
    ("20_re_tag", ["persist.re"]),
    ("21_b5_claims", ["b5.title", "b5.claim1", "b5.claim2", "b5.cp_key.*"]),
    ("22_b5_inset_frame_label", ["b5.inset_label", "b5.inset"]),
    ("23_b5_cp_legend", ["b5.cp_legend.high", "b5.cp_legend.low", "b5.cp_legend.bar"]),
    ("24_b5_bars", ["b5.bars_title", "b5.bars_axis.*", "b5.bar_label.*", "b5.bar_value.*", "b5.bar.*",
                    "b5.bars.axis", "b5.bars.sep"]),
    ("25_b6_sphere", ["b6.check", "b6.grid"]),
    ("26_b7_end_card", ["b7.end_title", "b7.end_sub"]),
]
_UNGROUPED = set()


def group_of(eid):
    for name, ids in LAYER_GROUPS:
        for i in ids:
            if eid == i or (i.endswith("*") and eid.startswith(i[:-1])):
                return name
    g = "90_" + eid.replace(".", "_")
    if eid not in _UNGROUPED:
        _UNGROUPED.add(eid)
        print(f"WARN compose.py: {eid!r} is in no LAYER_GROUPS entry; layer {g}")
    return g


@lru_cache(maxsize=64)
def font(size):
    return ImageFont.truetype(FONT, int(size), layout_engine=ImageFont.Layout.RAQM)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


_MEAS = ImageDraw.Draw(Image.new("RGB", (8, 8)))


def feats(word, tnum=False):
    f = ["tnum"] if tnum else []
    if "Cl" in word:
        f.append("cv05")
    return f or None


def textlen(t, size, tnum=False):
    return _MEAS.textlength(t, font=font(size), features=feats(t, tnum))


# ----------------------------------------------------------------------------- timing
def card_alpha(fr, f):
    """style.json animation: 1 on 'full'; fade_in a = ease((f - (s - 5)) / 5) on [s-4, s-1];
    fade_out a = ease((e + 5 - f) / 5) on [e+1, e+4].  Frame windows may wrap (the headline's
    fade-in is 686-689 before its full 0-81)."""
    s, e = fr["full"]
    fi, fo = fr.get("fade_in"), fr.get("fade_out")
    if s <= f <= e:
        return 1.0
    if fi and (fi[0] <= f <= fi[1]):
        s_eff = s if s > fi[1] else s + TOTAL          # wrapped: full starts after the loop
        return ease((f - (s_eff - 5)) / 5.0)
    if fo and (fo[0] <= f <= fo[1]):
        return ease((e + 5 - f) / 5.0)
    return 0.0


def settle_delay(n_words):
    """Per-word stagger of a settle card of n words: SET_DELAY (2), or less for a long card so that its
    last word starts SET_SPREAD (14) frames after the first (fix3 VC-6)."""
    if SET_SPREAD is None or n_words <= 1:
        return float(SET_DELAY)
    return min(float(SET_DELAY), float(SET_SPREAD) / (n_words - 1))


def n_words(text):
    """Words as draw_text counts them (k runs over every space-separated word of every line)."""
    return sum(len(line.split(" ")) for line in text.split("\n"))


def settle_dy(fr, f, k, n=1):
    """Galaxy settle: word k's (of n) downward offset at frame f; the rise starts on the first visible frame."""
    s0 = fr["fade_in"][0] if fr.get("fade_in") else fr["full"][0]
    if s0 > fr["full"][0]:                             # wrapped fade-in (not used for settle cards)
        s0 -= TOTAL
    g = f if f >= s0 else f + TOTAL
    return (1.0 - ease((g - s0 - k * settle_delay(n)) / float(SET_DUR))) * SET_RISE


def pulse_scale(f, p):
    """B4 lock pulse at frame f (p = the lock frame): grows over PULSE_RAMP frames, eases back over PULSE_DUR."""
    t = f - p
    if t < 0:
        return 1.0
    if t < PULSE_RAMP - 1:
        env = ease((t + 1) / float(PULSE_RAMP))
    else:
        env = 1.0 - ease((t - (PULSE_RAMP - 1)) / PULSE_DUR)
    return 1.0 + PULSE_AMP * env


# ----------------------------------------------------------------------------- text
def split_sup(word):
    if "^{" in word and word.endswith("}"):
        i = word.index("^{")
        return word[:i], word[i + 2:-1]
    return word, None


def line_width(line, size, tnum=False):
    space = textlen(" ", size, tnum)
    ws = line.split(" ")
    tot = 0.0
    for w in ws:
        b, sup = split_sup(w)
        tot += textlen(b, size, tnum) + (textlen(sup, round(size * SUP_SCALE), tnum) if sup else 0)
    return tot + space * (len(ws) - 1)


def block_size(text, size, tnum=False):
    f = font(size)
    asc, desc = f.getmetrics()
    lines = text.split("\n")
    wmax = max(line_width(l, size, tnum) for l in lines)
    h = (len(lines) - 1) * LEAD * size + asc + 0.6 * desc
    return wmax, h


def draw_text(d, text, size, x0, y0, x1, alpha, align="left", tnum=False, scale=1.0, dy_fn=None, draw=True, wa_fn=None):
    """Draw (or only measure, draw=False) a text block whose box top-left is (x0, y0); align within
    [x0, x1].  dy_fn(k) gives word k's vertical offset (settle); wa_fn(k), if given, word k's alpha factor
    (fix3b TB-9: the readout's new words fading in).  Returns the ink bbox."""
    if alpha <= 0.003:
        return None
    size_d = int(round(size * scale))
    f = font(size_d)
    asc, _ = f.getmetrics()
    A = int(round(255 * alpha))
    fill, stroke = WHITE + (A,), BLACK + (A,)
    bx = [1e9, 1e9, -1e9, -1e9]
    space = textlen(" ", size_d, tnum)
    k = 0
    for li, line in enumerate(text.split("\n")):
        lw = line_width(line, size_d, tnum)
        if align == "center":
            x = x0 + ((x1 - x0) - lw) / 2
        elif align == "right":
            x = x1 - lw
        else:
            x = x0
        ybase = y0 + asc + li * LEAD * size_d
        for w in line.split(" "):
            b, sup = split_sup(w)
            y = ybase + (dy_fn(k) if dy_fn else 0.0)
            ft = feats(b, tnum)
            if wa_fn is not None:
                Ak = int(round(255 * alpha * wa_fn(k)))
                fill, stroke = WHITE + (Ak,), BLACK + (Ak,)
            if draw and (wa_fn is None or Ak > 0):
                d.text((x, y), b, font=f, fill=fill, anchor="ls", features=ft, stroke_width=STROKE, stroke_fill=stroke)
            bb = _MEAS.textbbox((x, y), b, font=f, anchor="ls", features=ft, stroke_width=STROKE)
            bx = [min(bx[0], bb[0]), min(bx[1], bb[1]), max(bx[2], bb[2]), max(bx[3], bb[3])]
            x += textlen(b, size_d, tnum)
            if sup:
                fs = font(round(size_d * SUP_SCALE))
                ys = y - SUP_RISE * size_d
                if draw:
                    d.text((x, ys), sup, font=fs, fill=fill, anchor="ls", features=feats(sup, tnum), stroke_width=2,
                           stroke_fill=stroke)
                bb = _MEAS.textbbox((x, ys), sup, font=fs, anchor="ls", features=feats(sup, tnum), stroke_width=2)
                bx = [min(bx[0], bb[0]), min(bx[1], bb[1]), max(bx[2], bb[2]), max(bx[3], bb[3])]
                x += textlen(sup, round(size_d * SUP_SCALE), tnum)
            x += space
            k += 1
    return [float(v) for v in bx]


def text_bbox(text, size, x0, y0, x1, align="left", tnum=False, scale=1.0, dy_fn=None):
    """Ink bbox without drawing (same layout as draw_text)."""
    return draw_text(None, text, size, x0, y0, x1, 1.0, align, tnum, scale, dy_fn, draw=False)


# ----------------------------------------------------------------------------- helpers
def lerp_col(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def hexrgb(h):
    if isinstance(h, str):
        h = int(h, 16)
    return ((h >> 16) & 255, (h >> 8) & 255, h & 255)


def cp_colour(t):
    """Same map as car.html cpColor: piecewise linear in sRGB between the stops."""
    for (t0, c0), (t1, c1) in zip(CP_STOPS, CP_STOPS[1:]):
        if t <= t1:
            return lerp_col(hexrgb(c0), hexrgb(c1), (t - t0) / max(1e-9, t1 - t0))
    return hexrgb(CP_STOPS[-1][1])


def load_meta(out, f):
    p = Path(out) / "meta" / f"{f:04d}.json"
    return json.load(open(p)) if p.exists() else None


# ----------------------------------------------------------------------------- layout plan
EL = {e["id"]: e for e in TEXT["elements"]}
INSET = TEXT["inset"]["rect"]                    # car.html reads the same rectangle
INSET_FR = TEXT["inset"]["frames"]
CPL = TEXT["cp_legend"]
BL = TEXT["bars_layout"]
# B4 readout rows (readout.json layout_suggestion)
LS = READ["layout_suggestion"]
RO = dict(line_size=LS["line_text"]["size_px"], line_base=LS["line_text"]["baseline"],
          step_size=LS["step_text"]["size_px"], step_base=LS["step_text"]["baseline"],
          note_size=LS["note_text"]["size_px"], note_base=LS["note_text"]["baseline"], spark=LS["sparkline_box"])
RO_FRAMES = {"fade_in": READ.get("fade_in", [READ["frames_range"][0] - 4, READ["frames_range"][0] - 1]),
             "full": READ["frames_range"],
             "fade_out": READ.get("fade_out", [READ["frames_range"][1] + 1, READ["frames_range"][1] + 4])}
# tick on the timeline where the reported averaging window starts (numbers.json avg_window)
AVG_FROM = NUMS["avg_window"]["value"][0] / NUMS["steps"]["value"]
READ_BY_FRAME = {r["frame"]: r for r in READ["frames"]}
TL = STYLE["layout"]["timeline_bar"]


def scene_colours(out):
    """Take the data colours from the renderer that drew the frames (scene_info.json)."""
    global CP_STOPS, SLOW, FAST
    p = Path(out) / "scene_info.json"
    if not p.exists():
        return
    si = json.load(open(p))
    if si.get("cp_stops"):
        CP_STOPS = [(float(t), int(c)) for t, c in si["cp_stops"]]
    if si.get("tracer_cols"):
        SLOW, FAST = hexrgb(si["tracer_cols"][0]), hexrgb(si["tracer_cols"][1])


def air_label_offsets(out):
    """One offset (relative to the arrow's projected midpoint) for the 'Air' label's whole life,
    chosen so the label never touches the dilated car mask (galaxy annotate.place idea)."""
    e = EL.get("b2.air_label")
    if e is None:
        return None
    fr = e["frames"]
    frames = [f for f in range(fr["fade_in"][0], fr["fade_out"][1] + 1)]
    w, h = block_size(e["text"], e["size_px"])
    # fix5 (PV4-2/TV-8): above the arrow, the label's box bottom sits AIR_ABOVE_PX over the arrow's projected
    # midpoint (was 28). At 28 the label's ink (outline included) touched or overlapped the drawn arrow head on
    # f86-100 and kept <= 2 px on 43 frames: the cone's top rim is ~21 px above the axis near the label, not the
    # +-14 px the arrow3d box assumes. 35 keeps the ink >= 6 px from the drawn arrow (layers/png/04_arrow,
    # alpha > 32) on every frame; check_layout.py check 10 measures it.
    cands = [(-w / 2, -h - AIR_ABOVE_PX), (-w - 30, -h / 2), (30, -h / 2), (-w / 2, -h - 60), (-w / 2, 26)]
    best = None
    for ci, (dx, dy) in enumerate(cands):
        bad = 0
        for f in frames:
            m = load_meta(out, f)
            mk = Path(out) / "masks" / f"{f:04d}.png"
            if m is None or not mk.exists():
                continue
            ax, ay = m["arrow"]["mid"][:2]
            bx0 = min(max(ax + dx, M + 2), W - M - 2 - w)
            by0 = min(max(ay + dy, M + 2), H - M - 2 - h)
            b = [bx0, by0, bx0 + w, by0 + h]
            msk = np.asarray(Image.open(mk).convert("L")) > 127
            x0, y0, x1, y1 = (int(max(0, b[0] - 14)), int(max(0, b[1] - 14)), int(min(W, b[2] + 14)), int(min(H, b[3] + 14)))
            if x1 > x0 and y1 > y0 and msk[y0:y1, x0:x1].any():
                bad += 1
            if b[0] < M or b[2] > W - M or b[1] < M or b[3] > H - M:
                bad += 1
        if best is None or bad < best[0]:
            best = (bad, ci, dx, dy)
        if bad == 0:
            break
    return {"dx": best[2], "dy": best[3], "bad_frames": best[0], "cand": best[1], "w": w, "h": h}


# ----------------------------------------------------------------------------- one frame
def inset_rect(meta, f):
    """The inset viewport [x, y, w, h, alpha]: from the renderer's metadata; mask-only renders do
    not draw it, so fall back to text.json's rectangle and window (the ones car.html uses).
    None while group b5.inset is off (even where an older render's meta still has the inset)."""
    if not ON("b5.inset"):
        return None
    if meta is not None and meta.get("inset"):
        return meta["inset"]
    a = card_alpha(INSET_FR, f)
    return [INSET["x"], INSET["y"], INSET["w"], INSET["h"], a] if a > 0.001 else None


def compose(out, f, air, layout_only=False, layers=False, card=False):
    """One frame.  Normal: (RGB frame, boxes).  layers=True: ({group: RGBA canvas}, boxes), each
    element group drawn on its own transparent canvas with the same calls.  card=True (with layers):
    everything visible at f drawn at alpha 1 with no settle offset, bar growth or pulse."""
    meta = load_meta(out, f)
    ins = inset_rect(meta, f)
    src = Path(out) / "frames3d" / f"{f:04d}.png"
    base = None
    if not layers:
        base = Image.open(src).convert("RGBA") if (not layout_only and src.exists()) else Image.new("RGBA", (W, H), (13, 17, 23, 255))
    shared = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvases = {}
    boxes = []
    draw = not layout_only

    def cv(eid):
        """(canvas, ImageDraw) that element/graphic `eid` draws on."""
        if not layers:
            if "" not in canvases:
                canvases[""] = (shared, ImageDraw.Draw(shared))
            return canvases[""]
        g = group_of(eid)
        if g not in canvases:
            im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            canvases[g] = (im, ImageDraw.Draw(im))
        return canvases[g]

    def alpha_of(fr):
        a = card_alpha(fr, f)
        return (1.0 if a > 0.003 else 0.0) if card else a

    def add(eid, kind, b, a):
        if b is not None and a > 0.003:
            boxes.append([eid, kind, *[round(float(v), 1) for v in b], round(float(a), 4)])

    # --- text.json elements ---------------------------------------------------------
    for e in TEXT["elements"]:
        eid = e["id"]
        a = alpha_of(e["frames"])
        if a <= 0.003:
            continue
        dy_fn = ((lambda k, fr=e["frames"], n=n_words(e["text"]): settle_dy(fr, f, k, n))
                 if (e.get("mode") == "settle" and not card) else None)
        if eid == "b2.air_label":
            if meta is None or air is None:
                continue
            ax, ay = meta["arrow"]["mid"][:2]
            # kept inside the margins (the arrow may clip at the frame edge in the side views)
            x0 = min(max(ax + air["dx"], M + 2), W - M - 2 - air["w"])
            y0 = min(max(ay + air["dy"], M + 2), H - M - 2 - air["h"])
            tl, tp = meta["arrow"]["tail"], meta["arrow"]["tip"]
            add("b2.arrow3d", "graphic", [min(tl[0], tp[0]) - 4, min(tl[1], tp[1]) - 14,
                                          max(tl[0], tp[0]) + 4, max(tl[1], tp[1]) + 14], a)
            b = draw_text(cv(eid)[1], e["text"], e["size_px"], x0, y0, x0 + air["w"], a, draw=draw)
            add(eid, "text", b, a)
            continue
        if eid == "b3.equation" and e.get("png"):
            eq = Image.open(NUM / e["png"]).convert("RGBA")
            px, py = e["png_xy"]
            dy = dy_fn(0) if dy_fn else 0.0
            if draw:
                if a < 1:
                    ea = np.asarray(eq).copy()
                    ea[..., 3] = (ea[..., 3].astype(np.float32) * a).astype(np.uint8)
                    eq = Image.fromarray(ea, "RGBA")
                cv(eid)[0].alpha_composite(eq, (int(px), int(round(py + dy))))
            ib = e["png_meta"]["ink_bbox"]
            add(eid, "text", [px + ib[0], py + dy + ib[1], px + ib[2], py + dy + ib[3]], a)
            continue
        x0, y0, x1, _ = e["box"]
        b = draw_text(cv(eid)[1], e["text"], e["size_px"], x0, y0, x1, a, e["align"], e.get("tnum", False), dy_fn=dy_fn, draw=draw)
        add(eid, "text", b, a)

    # --- tracer legend: gradient bar under the words (slower | free stream | faster); the end
    #     speeds are text.json elements legend.tracers.lo/.hi under its ends (fix REN-2) ---------
    e = EL.get("legend.tracers")
    if e is not None:
        a = alpha_of(e["frames"])
        if a > 0.003:
            x0, y0, x1, y1 = e["box"]
            tw = line_width(e["text"], e["size_px"])
            gx0, gx1, gy0, gy1 = x0, x0 + tw, y1 + 6, y1 + 12
            if draw:
                d = cv("legend.tracers.bar")[1]
                for x in range(int(gx0), int(gx1)):
                    t = (x - gx0) / max(1, gx1 - gx0) * 2 - 1          # -1 slow .. +1 fast
                    c = lerp_col(NEUTRAL, SLOW if t < 0 else FAST, min(1, abs(t)) ** 0.6)   # as car.html
                    aa = (0.25 + 0.75 * min(1, abs(t) * 1.6)) * a       # free stream is (nearly) transparent
                    d.line([(x, gy0), (x, gy1)], fill=c + (int(255 * aa),))
            add("legend.tracers.bar", "graphic", [gx0, gy0, gx1, gy1], a)

    # --- B4 readout -------------------------------------------------------------------
    a = alpha_of(RO_FRAMES)
    if a > 0.003:
        fi = min(max(f, READ["frames_range"][0]), READ["frames_range"][1])
        r = READ_BY_FRAME[fi]
        sc = 1.0
        if r.get("pulse_at") is not None and f >= r["pulse_at"] and not card:
            sc = pulse_scale(f, r["pulse_at"])
        lsz = RO["line_size"]
        if ON("b4.readout"):
            asc = font(int(round(lsz * sc))).getmetrics()[0]
            y0 = RO["line_base"] - asc
            wa = None
            if r.get("pulse_at") is not None and not card and PULSE_WORDS > 1 and f - r["pulse_at"] < PULSE_WORDS - 1:
                # fix3b TB-9: the words the final line adds to the last counting line fade in with the pulse
                prev = READ_BY_FRAME.get(r["pulse_at"] - 1, {}).get("line_text", "")
                if prev and r["line_text"].startswith(prev) and r["line_text"] != prev:
                    k0 = len(prev.split(" "))
                    fa = ease((f - r["pulse_at"] + 1) / float(PULSE_WORDS))
                    wa = lambda k, k0=k0, fa=fa: fa if k >= k0 else 1.0
            b = draw_text(cv("b4.readout.line")[1], r["line_text"], lsz, M, y0, W - M, a, tnum=True, scale=sc, draw=draw,
                          wa_fn=wa)
            add("b4.readout.line", "text", b, a)
            ssz = RO["step_size"]
            y0 = RO["step_base"] - font(ssz).getmetrics()[0]
            b = draw_text(cv("b4.readout.step")[1], r["step_text"], ssz, M, y0, W - M, a, tnum=True, draw=draw)
            add("b4.readout.step", "text", b, a)
        if r.get("note_text") and ON("b4.readout.note"):
            nsz = RO["note_size"]
            na = a * ease((f - r["pulse_at"] + 1) / 6.0) if (r.get("pulse_at") is not None and not card) else a
            y0 = RO["note_base"] - font(nsz).getmetrics()[0]
            b = draw_text(cv("b4.readout.note")[1], r["note_text"], nsz, M, y0, W - M, na, draw=draw)
            add("b4.readout.note", "text", b, na)
        # timeline bar: progress = step / 12,000; tick where the averaging window starts
        A = int(255 * a)
        x0, x1, y, hh = TL["x0"], TL["x1"], TL["y"], TL["h"]
        p = float(r["progress"])
        if draw and ON("b4.progress"):
            d = cv("b4.timeline")[1]
            d.rectangle([x0, y, x1, y + hh], fill=TRACK + (A,))
            if p > 0:
                d.rectangle([x0, y, x0 + (x1 - x0) * p, y + hh], fill=WHITE + (A,))
            xt = x0 + (x1 - x0) * AVG_FROM
            d.rectangle([xt - 2, y - 9, xt + 2, y + hh + 9], fill=(WHITE if p >= AVG_FROM else TICK_UNLIT) + (A,))
        if ON("b4.progress"):
            add("b4.timeline", "graphic", [x0, y - 9, x1, y + hh + 9], a)
        # sparkline: the running Cl estimate up to this frame's step
        sx0, sy0, sx1, sy1 = RO["spark"]
        pts = READ["sparkline"]["points"]
        n = int(r.get("spark_n", 0))
        allv = np.array([q[1] for q in pts])
        lo, hi = READ["sparkline"].get("y_range") or [min(0.0, float(allv.min())), max(0.0, float(allv.max()))]
        smax = float(pts[-1][0])
        X = lambda s: sx0 + (sx1 - sx0) * (s / smax)
        Y = lambda v: sy1 - (sy1 - sy0) * (v - lo) / (hi - lo)
        if draw and ON("b4.sparkline"):
            d = cv("b4.sparkline")[1]
            yz = Y(0.0)
            for xx in range(int(sx0), int(sx1), 14):
                d.line([(xx, yz), (min(xx + 7, sx1), yz)], fill=(150, 150, 150, int(A * 0.8)), width=2)
            if n >= 2:
                seg = [(X(q[0]), Y(q[1])) for q in pts[:n]]
                d.line(seg, fill=BLACK + (A,), width=6, joint="curve")
                d.line(seg, fill=WHITE + (A,), width=3, joint="curve")
                cx, cy = seg[-1]
                d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=WHITE + (A,), outline=BLACK + (A,), width=2)
        if ON("b4.sparkline"):
            add("b4.sparkline", "graphic", [sx0 - 6, sy0 - 6, sx1 + 6, sy1 + 6], a)
            lab = READ["sparkline"].get("series", "cl")
            lab = SPARK_LABEL if lab.lower() == "cl" else lab
            lsz2 = 32
            y0 = sy0 - 10 - font(lsz2).getmetrics()[0]
            b = draw_text(cv("b4.sparkline.label")[1], lab, lsz2, sx0, y0, sx0 + 80, a, draw=draw)
            add("b4.sparkline.label", "text", b, a)

    # --- B5: lift by part (white bars, no per-row numbers; the total's value is a text element) ---
    rows = TEXT["bars"]
    lab0 = EL.get("b5.bar_label." + rows[0]["key"])
    if lab0 is not None:
        a = alpha_of(lab0["frames"])
        if a > 0.003:
            smax = float(TEXT["bars_axis"]["scale_max_abs"])
            zx, Lpx, hb = BL["zero_x"], BL["lift_px"], BL["bar_half_h"]
            grow = 1.0 if card else ease((f - lab0["frames"]["fade_in"][0]) / 12.0)    # bars grow in over 12 frames
            A = int(255 * a)
            ys = []
            for r in rows:
                lab = EL["b5.bar_label." + r["key"]]
                asc = font(lab["size_px"]).getmetrics()[0]
                yc = r["row_top_px"] + asc - 0.36 * lab["size_px"]       # visual centre of the cap height
                ys.append(yc)
                L = Lpx * float(r["cl"]) / smax * grow
                xa, xb = sorted([zx, zx + L])
                if draw and abs(xb - xa) >= 1:
                    cv("b5.bar." + r["key"])[1].rounded_rectangle([xa, yc - hb, xb, yc + hb], radius=3, fill=BAR_COL + (A,),
                                                                outline=BLACK + (A,), width=2)
                add("b5.bar." + r["key"], "graphic", [xa, yc - hb - 1, xb, yc + hb + 1], a)
            if draw:
                cv("b5.bars.axis")[1].line([(zx, ys[0] - 20), (zx, ys[-1] + 20)], fill=WHITE + (int(A * 0.85),), width=2)
                sy = BL["sep_y"]
                cv("b5.bars.sep")[1].line([(BL["label_x"], sy), (zx + Lpx, sy)], fill=WHITE + (int(A * 0.45),), width=1)
            add("b5.bars.axis", "graphic", [zx - 1, ys[0] - 20, zx + 1, ys[-1] + 20], a)
            add("b5.bars.sep", "graphic", [BL["label_x"], BL["sep_y"] - 1, zx + Lpx, BL["sep_y"] + 1], a)

    # --- B5: vertical Cp colour bar (top = pressure, bottom = suction, middle = the surrounding air);
    #     the words are text.json elements b5.cp_legend.high/.low ---------------------------------
    a = alpha_of(CPL["frames"]) if ON("b5.cp_legend") else 0.0
    if a > 0.003:
        lay = CPL["layout"]
        bx0, bx1, by0, by1 = lay["bar_x"], lay["bar_x"] + lay["bar_w"], lay["y0"], lay["y1"]
        A = int(255 * a)
        if draw:
            d = cv("b5.cp_legend.bar")[1]
            for y in range(int(by0), int(by1) + 1):
                t = 1.0 - (y - by0) / max(1, by1 - by0)              # 1 = pressure (top) .. 0 = suction
                d.line([(bx0, y), (bx1, y)], fill=cp_colour(t) + (A,))
            d.rectangle([bx0 - 1, by0 - 1, bx1 + 1, by1 + 1], outline=BLACK + (A,), width=1)
        add("b5.cp_legend.bar", "graphic", [bx0 - 1, by0 - 1, bx1 + 1, by1 + 1], a)

    # --- B5: colour key under the claim (group b5.cp_key): a chip left of each word, filled with the
    #     renderer's Cp colour at t (scene_info.json cp_stops); it moves with its word's settle --------
    ck = TEXT.get("cp_key")
    if ck and ON("b5.cp_key"):
        lay = ck["layout"]
        for wid, t, gid in ((ck["word_ids"][0], lay["t_low"], "b5.cp_key.chip.low"),
                            (ck["word_ids"][1], lay["t_high"], "b5.cp_key.chip.high")):
            e = EL.get(wid)
            if e is None:
                continue
            a = alpha_of(e["frames"])
            if a <= 0.003:
                continue
            dy = settle_dy(e["frames"], f, 0) if (e.get("mode") == "settle" and not card) else 0.0
            yc = e["box"][1] + dy + font(e["size_px"]).getmetrics()[0] - 0.36 * e["size_px"]   # cap-height centre
            x1 = e["box"][0] - lay["chip_gap"]
            x0, y0, y1 = x1 - lay["chip_w"], yc - lay["chip_h"] / 2, yc + lay["chip_h"] / 2
            A = int(round(255 * a))
            if draw:
                cv(gid)[1].rounded_rectangle([x0, y0, x1, y1], radius=lay["chip_radius"], fill=cp_colour(t) + (A,),
                                             outline=BLACK + (A,), width=lay["outline_px"])
            add(gid, "graphic", [x0, y0, x1, y1], a)

    # --- B5: inset outline -------------------------------------------------------------
    if ins is not None:
        ix, iy, iw, ih, ia = ins
        if card:
            ia = 1.0 if ia > 0.003 else 0.0
        if draw:
            cv("b5.inset")[1].rectangle([ix, iy, ix + iw - 1, iy + ih - 1], outline=(255, 255, 255, int(255 * 0.22 * ia)), width=1)
        add("b5.inset", "graphic", [ix, iy, ix + iw, iy + ih], ia)

    if layers:
        return {g: c[0] for g, c in canvases.items()}, boxes
    if layout_only:
        return None, boxes
    out_im = Image.alpha_composite(base, shared).convert("RGB")
    return out_im, boxes


def frames_arg(s):
    if s == "all":
        return list(range(TOTAL))
    if "-" in s and "," not in s:
        a, b = map(int, s.split("-"))
        return list(range(a, b + 1))
    return [int(v) for v in s.split(",")]


def element_frames():
    """id -> its frame window (fade_in / full / fade_out) for everything compose() draws."""
    fr = {e["id"]: e["frames"] for e in TEXT["elements"]}
    if "legend.tracers" in EL:                     # group tracer_legend is off in the smoke cut: no legend, no bar
        fr["legend.tracers.bar"] = EL["legend.tracers"]["frames"]
    for k, g in (("b4.readout.line", "b4.readout"), ("b4.readout.step", "b4.readout"), ("b4.readout.note", "b4.readout.note"),
                 ("b4.timeline", "b4.progress"), ("b4.sparkline", "b4.sparkline"), ("b4.sparkline.label", "b4.sparkline")):
        if ON(g) and (k != "b4.readout.note" or any(r.get("note_text") for r in READ["frames"])):
            fr[k] = RO_FRAMES
    lab0 = EL.get("b5.bar_label." + TEXT["bars"][0]["key"])
    if lab0 is not None:
        for r in TEXT["bars"]:
            fr["b5.bar." + r["key"]] = lab0["frames"]
        fr["b5.bars.axis"] = fr["b5.bars.sep"] = lab0["frames"]
    if ON("b5.cp_legend"):
        fr["b5.cp_legend.bar"] = CPL["frames"]
    if ON("b5.inset"):
        fr["b5.inset"] = INSET_FR
    ck = TEXT.get("cp_key")
    if ck and ON("b5.cp_key"):
        for wid, gid in zip(ck["word_ids"], ("b5.cp_key.chip.low", "b5.cp_key.chip.high")):
            if wid in EL:
                fr[gid] = EL[wid]["frames"]
    return fr


def window(fr):
    """Frames from the first fade-in frame to the last fade-out frame (may wrap the loop)."""
    a, b = fr["fade_in"][0], fr["fade_out"][1]
    return set(range(a, b + 1)) if a <= b else set(range(a, TOTAL)) | set(range(0, b + 1))


def runs(frames):
    fs, out = sorted(frames), []
    for f in fs:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def group_members():
    """layer name -> the element/graphic ids it holds (in draw order)."""
    mem = {}
    for eid in element_frames():
        mem.setdefault(group_of(eid), []).append(eid)
    order = [g for g, _ in LAYER_GROUPS] + sorted(g for g in mem if g not in dict(LAYER_GROUPS))
    return {g: mem[g] for g in order if g in mem}


def switched_off_layers():
    """layer name -> the element groups (text.json 'groups') that would draw on it, for every 2D layer of
    LAYER_GROUPS on which nothing is on: all its groups are switched off in copy.json."""
    mem = group_members()
    out = {}
    for g, _ in LAYER_GROUPS:
        if g not in mem:
            out[g] = sorted(k for k, v in (GROUPS or {}).items() if v["layer"] == g)
    return out


def save_layer(im, path):
    """Straight-alpha RGBA PNG; colour zeroed where alpha is 0.  False (nothing written) if empty."""
    arr = np.array(im)
    a = arr[..., 3]
    if not a.any():
        return False
    arr[a == 0] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, "RGBA").save(path, compress_level=6)
    return True


def guide_margins(path):
    """Transparent editor guide: the 64 px safe margins, the text bands and the camera's car box."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lab = font(22)
    red, cyan, amber, green = (255, 70, 70), (80, 220, 255), (255, 190, 60), (120, 230, 140)
    for r in ([0, 0, W - 1, M - 1], [0, H - M, W - 1, H - 1], [0, M, M - 1, H - M - 1], [W - M, M, W - 1, H - M - 1]):
        d.rectangle(r, fill=red + (60,))
    d.rectangle([M, M, W - M - 1, H - M - 1], outline=red + (230,), width=2)
    d.text((M + 6, H - M + 8), f"safe area: {M} px margins (no text outside)", font=lab, fill=red + (255,))
    bands = STYLE["layout"]["bands_this_video"]
    for name, (y0, y1), col in (("top text band", bands["top"], cyan), ("car band", bands["car"], amber),
                                ("bottom text band", bands["bottom"], cyan)):
        d.rectangle([M, max(y0, M), W - M - 1, min(y1, H - M) - 1], outline=col + (200,), width=2)
        d.text((W - M - 8, max(y0, M) + 6), f"{name} y {y0}-{y1}", font=lab, fill=col + (255,), anchor="ra")
    cb = TEXT["car_box"]["normal"]
    x0, x1, y0, y1 = cb["x0"], cb["x1"], cb["y0"], cb["y1"]
    for x in range(int(x0), int(x1), 16):
        d.line([(x, y0), (min(x + 8, x1), y0)], fill=green + (220,), width=2)
        d.line([(x, y1), (min(x + 8, x1), y1)], fill=green + (220,), width=2)
    for y in range(int(y0), int(y1), 16):
        d.line([(x0, y), (x0, min(y + 8, y1))], fill=green + (220,), width=2)
        d.line([(x1, y), (x1, min(y + 8, y1))], fill=green + (220,), width=2)
    d.text((x0 + 8, y1 - 8), "camera fit box for the car (beats 2-6)", font=lab, fill=green + (255,), anchor="ld")
    tl = STYLE["layout"]["timeline_bar"]
    if ON("b4.progress"):
        d.rectangle([tl["x0"], tl["y"], tl["x1"], tl["y"] + tl["h"]], outline=amber + (200,), width=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def write_manifest(path, out, dest, spans, members):
    old = json.load(open(path)) if path.exists() else {}
    prev = {L["name"]: L for L in old.get("layers", [])}
    efr = element_frames()
    copy_keys = {}
    for k, e in (COPY or {}).items():
        for g in str(e.get("layer", "")).split(", "):       # 'layer' may name several, comma-separated
            copy_keys.setdefault(g, []).append(k)
    off = switched_off_layers()
    for g, groups in off.items():
        prev[g] = {
            "name": g, "order": int(g.split("_")[0]), "folder": str(dest / g), "files": "none (switched off)",
            "switched_off": True, "groups_off": groups,
            "switched_off_note": "every element group drawn on this layer is off in copy.json 'groups' "
                                 "(enabled false); compose.py writes no PNGs and no text card for it. Set a group's "
                                 "enabled to true and run python3 edit/apply_wording.py to bring it back.",
            "span": {"runs": [], "frames": 0, "seconds": []}, "expected_window": [], "span_matches_window": True,
            "element_ids": [], "copy_json_entries": copy_keys.get(g, []), "text_card": None,
            "blend": "normal: straight-alpha over, 8-bit sRGB",
            "command": f"cd {HERE} && python3 compose.py {out} all --layers {dest} --only {g}",
        }
    for g, ids in members.items():
        if g not in spans:
            continue
        exp = set().union(*(window(efr[i]) for i in ids))
        fr = spans[g]
        prev[g] = {
            "name": g, "order": int(g.split("_")[0]), "folder": str(dest / g), "files": "%04d.png (video frame number)",
            "span": {"runs": runs(fr), "frames": len(fr),
                     "seconds": [[a / 30.0, (b + 1) / 30.0] for a, b in runs(fr)]},
            "expected_window": runs(exp), "span_matches_window": set(fr) == exp,
            "element_ids": ids, "copy_json_entries": copy_keys.get(g, []),
            "text_card": str(dest.parent / "text_cards" / f"{g}.png"),
            "blend": "normal: straight-alpha over, 8-bit sRGB",
            "command": f"cd {HERE} && python3 compose.py {out} all --layers {dest} --only {g}",
        }
    doc = {
        "about": "2D layers (text and graphics) of the Aero F1 video, written by render/compose.py --layers. Each is a "
                 "full-canvas 1080x1350 straight-alpha RGBA PNG sequence; stack them in 'order' (low = bottom) over "
                 "the 3D layers (or over <render dir>/frames3d) with Normal blending. compose.py applies no full-frame "
                 "effect (no scrim, vignette, darkening or grain), so there is no such layer.",
        "canvas": [W, H], "fps": STYLE["canvas"]["fps"], "frames": TOTAL, "render_dir": str(out),
        "render_dir_note": "the 3D render whose meta/ (arrow and inset positions), masks/ (Air label placement) and "
                           "scene_info.json (colours) the 2D layers follow; compose.py only reads it",
        "command_all": f"cd {HERE} && python3 compose.py {out} all --layers {dest}",
        "command_cards": f"cd {HERE} && python3 compose.py {out} --cards {dest.parent / 'text_cards'}",
        "wording": str(VIDEO / "edit" / "copy.json") + " (see edit/HOW_TO_EDIT_TEXT.md)",
        "layers": sorted(prev.values(), key=lambda L: L["order"]),
    }
    if "verification" in old:
        doc["verification"] = old["verification"]
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


def main_layers(out, frames, dest, only):
    scene_colours(out)
    air = air_label_offsets(out)
    members = group_members()
    off = switched_off_layers()                  # nothing on: their PNGs are removed, no files written
    known = list(members) + [g for g in off if g not in members]
    groups = [g for g in known if (not only or g in only)]
    if only and set(only) - set(known):
        raise SystemExit(f"unknown layer(s): {sorted(set(only) - set(known))}; known: {known}")
    spans = {g: [] for g in groups}
    todo = set(frames)
    if only:                         # only the selected layers' windows need drawing (stale files elsewhere are removed)
        efr = element_frames()
        todo = set().union(*(window(efr[i]) for g in groups for i in members.get(g, [])))
        if any("b5.inset" in members.get(g, []) for g in groups):   # the inset outline follows the renderer's meta
            todo |= {f for f in frames if (load_meta(out, f) or {}).get("inset")}
        todo &= set(frames)
    t0 = time.time()
    for f in frames:
        if f not in todo:
            for g in groups:
                (dest / g / f"{f:04d}.png").unlink(missing_ok=True)
            continue
        cvs, _ = compose(out, f, air, layers=True)
        for g in groups:
            p = dest / g / f"{f:04d}.png"
            if g in cvs and save_layer(cvs[g], p):
                spans[g].append(f)
            elif p.exists():
                p.unlink()                                   # stale file from an earlier render
    if len(frames) == TOTAL:
        write_manifest(dest.parent / "layers_2d.json", out, dest, spans, members)
    print(f"layers: {len(groups)} groups x {len(frames)} frames in {time.time() - t0:.1f} s; air label {air}")
    for g in groups:
        print(f"  {g}: " + (f"switched off (groups {', '.join(off[g])}): no files" if g in off else
                            f"{len(spans[g])} files, runs {runs(spans[g])}"))


def main_cards(out, dest):
    scene_colours(out)
    air = air_label_offsets(out)
    efr = element_frames()
    for g, ids in group_members().items():
        fulls = [efr[i]["full"] for i in ids]
        f = min(e for _, e in fulls)                      # last frame on which every member is fully on
        assert f >= max(s for s, _ in fulls), g
        cvs, _ = compose(out, f, air, layers=True, card=True)
        ok = g in cvs and save_layer(cvs[g], dest / f"{g}.png")
        print(f"  card {g}: frame {f}{'' if ok else ' (nothing drawn)'}")
    for g, groups in switched_off_layers().items():          # no card for a layer that is switched off
        had = (dest / f"{g}.png").exists()
        (dest / f"{g}.png").unlink(missing_ok=True)
        print(f"  card {g}: switched off (groups {', '.join(groups)})" + ("; old card removed" if had else ""))
    guide_margins(dest / "_guide_margins.png")
    print(f"cards and guide in {dest}")


def main():
    args = [a for a in sys.argv[1:]]
    opt = {}
    for k in ("--layers", "--only", "--cards"):
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i:i + 2]
    out = Path(args[0])
    frames = frames_arg(args[1] if len(args) > 1 and not args[1].startswith("--") else "all")
    if "--cards" in opt:
        return main_cards(out, Path(opt["--cards"]))
    if "--layers" in opt:
        only = opt["--only"].split(",") if "--only" in opt else None
        return main_layers(out, frames, Path(opt["--layers"]), only)
    layout_only = "--layout-only" in sys.argv
    (out / "frames").mkdir(parents=True, exist_ok=True)
    scene_colours(out)
    air = air_label_offsets(out)
    lay_p = out / "layout.json"
    lay = json.load(open(lay_p)) if lay_p.exists() else {"frames": {}}
    lay["air_label"] = air
    lay["inset"] = INSET
    lay["cp_stops"] = CP_STOPS
    t0 = time.time()
    for f in frames:
        im, boxes = compose(out, f, air, layout_only)
        if im is not None:
            im.save(out / "frames" / f"{f:04d}.png", compress_level=3)
        lay["frames"][str(f)] = boxes
    key = "compose_layout_s_per_frame" if layout_only else "compose_s_per_frame"
    lay[key] = (time.time() - t0) / max(1, len(frames))
    json.dump(lay, open(lay_p, "w"))
    print(f"composed {len(frames)} frames ({'layout only' if layout_only else 'images'}) in "
          f"{time.time() - t0:.1f} s; air label {air}")


if __name__ == "__main__":
    main()
