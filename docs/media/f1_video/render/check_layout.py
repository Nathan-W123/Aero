"""Layout checks for the composited video.

    python3 check_layout.py <out dir>

Needs <out>/layout.json (compose.py, every frame: python3 compose.py <out> all --layout-only)
and <out>/masks/%04d.png (capture.mjs, car silhouette white on black).

Checks, per frame and per drawn box (text and graphics, alpha > 0.003):
  1. car clearance: no box intersects the car mask dilated by DILATE px (10)
  2. margins: every text ink box (stroke included) lies inside the 64 px margins, allowing the
     3 px stroke to reach 61 px (the glyphs themselves start at >= 64)
  3. bands: text other than the 'Air' label sits in the top band (bottom <= 330) or the bottom
     band (top >= 1000)
  4. no two visible text boxes of different elements overlap
  5. hold: every card (text.json element, plus the B4 readout line) is at full opacity
     (alpha >= 0.999) on at least 60 consecutive frames (2 s at 30 fps)
  6. the full-opacity window of each card starts on its beat's first frame or later and its
     fade-in ends exactly there (alpha 1 from 'full'[0])
Writes <out>/layout_check.json and prints a summary; exit status 1 if any check fails.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

HERE = Path(__file__).resolve().parent
NUM = HERE.parent / "numbers"
STYLE = json.load(open(NUM / "style.json"))
TEXT = json.load(open(NUM / "text.json"))
W, H = STYLE["canvas"]["width"], STYLE["canvas"]["height"]
M = int(STYLE["layout"]["margin"])
STROKE = int(STYLE["stroke"]["text_px"])
DILATE = 10
TOP_BAND, BOTTOM_BAND = 330, 1000
FREE_IN_MIDDLE = {"b2.air_label"}
HOLD = 60
ARROW_HALF_PX = 12          # half the drawn arrow's on-screen thickness (head included), generous


def arrow_clearance(meta, dist):
    """Smallest distance (px) from the 3D arrow's projected shaft to the car mask, minus its
    half thickness.  The arrow is 3D content drawn by car.html, not a compositor box."""
    tl, tp = np.array(meta["arrow"]["tail"][:2]), np.array(meta["arrow"]["tip"][:2])
    best = 1e9
    for t in np.linspace(0, 1, 64):
        x, y = tl + (tp - tl) * t
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < W and 0 <= iy < H:
            best = min(best, float(dist[iy, ix]))
    return best - ARROW_HALF_PX


def raster(eid, f, out_meta_dir):
    """Stroke-included alpha mask of one text element at frame f, drawn as compose.py draws it."""
    import compose as C
    from PIL import ImageDraw
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    e = C.EL[eid]
    x0, y0, x1, _ = e["box"]
    C.draw_text(d, e["text"], e["size_px"], x0, y0, x1, 1.0, e["align"], e.get("tnum", False))
    return np.asarray(layer)[..., 3] > 0


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def main():
    out = Path(sys.argv[1])
    lay = json.load(open(out / "layout.json"))
    frames = sorted(int(k) for k in lay["frames"])
    st = disk(DILATE)
    fails = {"car": [], "margin": [], "band": [], "overlap": [], "hold": [], "missing_mask": []}
    min_clear = {}            # element -> smallest distance in px between box and car mask
    alpha = {}                # element -> {frame: max alpha}
    pix_cache, bbox_only = {}, set()
    from scipy.ndimage import distance_transform_edt
    for f in frames:
        boxes = lay["frames"][str(f)]
        mp = out / "masks" / f"{f:04d}.png"
        if not mp.exists():
            fails["missing_mask"].append(f)
            m = None
        else:
            m = np.asarray(Image.open(mp).convert("L")) > 127
            md = binary_dilation(m, structure=st)
            dist = distance_transform_edt(~m)
        texts = []
        for eid, kind, x0, y0, x1, y1, a in boxes:
            alpha.setdefault(eid, {})
            alpha[eid][f] = max(alpha[eid].get(f, 0.0), a)
            if eid == "b2.arrow3d":
                mt = out / "meta" / f"{f:04d}.json"
                if m is not None and mt.exists():
                    c = arrow_clearance(json.load(open(mt)), dist)
                    min_clear[eid] = min(min_clear.get(eid, 1e9), c)
                    if c < DILATE:
                        fails["car"].append([f, eid, round(c, 1)])
                continue
            ix0, iy0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
            ix1, iy1 = min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
            if m is not None and ix1 > ix0 and iy1 > iy0:
                hit = md[iy0:iy1, ix0:ix1].any()
                dmin = float(dist[iy0:iy1, ix0:ix1].min())
                key = eid.split(".tick")[0].split(".word")[0]
                min_clear[key] = min(min_clear.get(key, 1e9), dmin)
                if hit:
                    fails["car"].append([f, eid, round(dmin, 1)])
            if kind == "text":
                if x0 < M - STROKE - 0.5 or x1 > W - M + STROKE + 0.5 or y0 < M - STROKE - 0.5 or y1 > H - M + STROKE + 0.5:
                    fails["margin"].append([f, eid, [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]])
                if eid not in FREE_IN_MIDDLE and not (y1 <= TOP_BAND or y0 >= BOTTOM_BAND):
                    fails["band"].append([f, eid, [round(y0, 1), round(y1, 1)]])
                texts.append((eid, x0, y0, x1, y1))
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                a_, b_ = texts[i], texts[j]
                if a_[0] == b_[0]:
                    continue
                if a_[0].startswith("b5.cp_legend") and b_[0].startswith("b5.cp_legend"):
                    pass
                ox = min(a_[3], b_[3]) - max(a_[1], b_[1])
                oy = min(a_[4], b_[4]) - max(a_[2], b_[2])
                if ox > 0 and oy > 0:
                    pair = (a_[0], b_[0])
                    if pair not in pix_cache:
                        try:
                            pix_cache[pair] = int((raster(a_[0], f, None) & raster(b_[0], f, None)).sum())
                        except KeyError:            # renderer-placed pieces: keep the box result
                            pix_cache[pair] = -1
                    n = pix_cache[pair]
                    if n == 0:
                        bbox_only.add(pair)
                    else:
                        fails["overlap"].append([f, a_[0], b_[0], round(ox, 1), round(oy, 1), n])
    # hold: longest run of full opacity per card
    holds = {}
    cards = [e["id"] for e in TEXT["elements"]] + ["b4.readout.line"]
    for eid in cards:
        al = alpha.get(eid, {})
        best, run, start, bstart = 0, 0, None, None
        for f in range(STYLE["canvas"]["frames"]):
            if al.get(f, 0.0) >= 0.999:
                run += 1
                if run == 1:
                    start = f
                if run > best:
                    best, bstart = run, start
            else:
                run = 0
        # a window that wraps the loop end (the headline: fade-in 686-689, full 0-81)
        if al.get(0, 0) >= 0.999 and al.get(STYLE["canvas"]["frames"] - 1, 0) >= 0.999:
            pass
        holds[eid] = {"frames": best, "seconds": round(best / STYLE["canvas"]["fps"], 2), "from": bstart}
        if best < HOLD:
            fails["hold"].append([eid, best])
    # full-from-first-frame check against text.json
    starts = []
    for e in TEXT["elements"]:
        s0 = e["frames"]["full"][0]
        a0 = alpha.get(e["id"], {}).get(s0, 0.0)
        starts.append([e["id"], s0, round(a0, 4)])
    start_fail = [s for s in starts if s[2] < 0.999 and s[0] not in ("b2.air_label",)]
    res = {
        "frames_checked": len(frames), "dilate_px": DILATE, "margin_px": M, "stroke_px": STROKE,
        "fail_counts": {k: len(v) for k, v in fails.items()},
        "fails_sample": {k: v[:20] for k, v in fails.items()},
        "min_clearance_px": {k: round(v, 1) for k, v in sorted(min_clear.items(), key=lambda kv: kv[1])},
        "hold": holds, "full_at_first_frame_fail": start_fail,
        "bbox_touch_without_pixel_overlap": sorted(" / ".join(p) for p in bbox_only),
    }
    json.dump(res, open(out / "layout_check.json", "w"), indent=1)
    ok = all(len(v) == 0 for v in fails.values()) and not start_fail
    print(f"frames {len(frames)}  fails {res['fail_counts']}  start-fails {len(start_fail)}")
    worst = list(res["min_clearance_px"].items())[:6]
    print("closest to the car (px):", worst)
    short = sorted(holds.items(), key=lambda kv: kv[1]["frames"])[:5]
    print("shortest holds:", [(k, v["seconds"]) for k, v in short])
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)



if __name__ == "__main__":
    main()
