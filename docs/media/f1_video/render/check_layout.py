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
  7. switched off: no box on any frame belongs to an element group that is off (text.json 'groups',
     from copy.json), and the inset is not on screen while b5.inset is off (text.json inset.frames
     never visible, no 'b5.inset' box)
  8. drawn: every element and graphic of every group that is on draws on at least one frame
  9. inset_3d: the 3D underside panel (layer 06, drawn by car.html into frames3d) matches group b5.inset.
     Read from the pixels of <out>/frames3d, not from text.json or meta/ (meta can come from an older
     capture): while b5.inset is off no frame may show the panel; while it is on every frame of
     text.json inset.frames 'full' must show it.  See inset_signature() for the test.
 10. air_arrow (fix5, PV4-2/TV-8): on every frame the 'Air' label is drawn, its ink (3 px outline included,
     drawn as compose.py draws it at layout.json air_label's offset, at full opacity) keeps at least
     AIR_GAP_MIN_PX from the drawn 3D arrow: the pixels of layer 04_arrow (../layers/png/04_arrow/%04d.png,
     alpha > 32), the same layer frames3d is stacked from. check 1 tests the arrow against the car from its
     projected axis; this one tests the label against the arrow's real pixels (head included). Without
     ../layers/png/04_arrow the check is reported as skipped (layout_check.json air_arrow).
Writes <out>/layout_check.json and prints a summary; exit status 1 if any check fails.

    python3 check_layout.py --inset-only <dir>    # only check 9, on <dir>/frames3d (no layout.json needed):
                                                  # PASS = frames3d agrees with b5.inset in numbers/text.json
    python3 check_layout.py <out> --skip-3d       # leave check 9 out (an <out> without frames3d)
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
AIR_GAP_MIN_PX = 6          # check 10: least gap between the 'Air' label's ink and the drawn arrow's pixels
ARROW_ALPHA_MIN = 32        # check 10: an arrow / label pixel counts where its alpha is above this (12.5%)
ARROW_PNG = HERE.parent / "layers" / "png" / "04_arrow"
GROUPS = TEXT.get("groups")  # element groups (copy.json); an older text.json has none: nothing is off


def on(group):
    return True if GROUPS is None else GROUPS[group]["enabled"]


def _match(pats, eid):
    return any(eid == p or (p.endswith("*") and eid.startswith(p[:-1])) for p in pats)


OFF_IDS = [i for g, v in (GROUPS or {}).items() if not v["enabled"] for i in v["elements"] + v["graphics"]]
ON_IDS = {g: v["elements"] + v["graphics"] for g, v in (GROUPS or {}).items() if v["enabled"]}


# ---- check 9: is the 3D underside panel in a frame?  car.html clears the inset rect to one colour
# (BG faded to INSET_BG 0x161d27) and draws the car from below on it, with no road or air: an opaque
# rectangle with a hard edge.  edge = share of the rect's border pixels (all four sides) where the 2 px
# just inside and the 2 px just outside differ by more than 2 levels; flat = share of the rect at its
# most common colour.  Measured on frames3d: with the panel (final_v3, frames 416-483) edge 0.99-1.00 and
# flat 0.60; without it (01-05 stacked, all 690 frames) edge <= 0.15 and flat <= 0.19.
INSET_EDGE_MIN, INSET_FLAT_MIN = 0.5, 0.4


def inset_signature(rgb, rect):
    x, y, w, h = int(rect["x"]), int(rect["y"]), int(rect["w"]), int(rect["h"])
    a = rgb.astype(np.int16)
    sides = [(a[y + 1:y + 3, x:x + w].mean(0), a[y - 3:y - 1, x:x + w].mean(0)),                  # top
             (a[y + h - 3:y + h - 1, x:x + w].mean(0), a[y + h + 1:y + h + 3, x:x + w].mean(0)),  # bottom
             (a[y:y + h, x + 1:x + 3].mean(1), a[y:y + h, x - 3:x - 1].mean(1)),                  # left
             (a[y:y + h, x + w - 3:x + w - 1].mean(1), a[y:y + h, x + w + 1:x + w + 3].mean(1))]  # right
    step = np.concatenate([np.abs(i - o).max(-1) for i, o in sides])
    r = rgb[y:y + h, x:x + w].reshape(-1, 3).astype(np.int32)
    _, cnt = np.unique((r[:, 0] << 16) | (r[:, 1] << 8) | r[:, 2], return_counts=True)
    return float((step > 2).mean()), float(cnt.max() / len(r))


def inset_present(path, rect):
    edge, flat = inset_signature(np.asarray(Image.open(path).convert("RGB")), rect)
    return (edge > INSET_EDGE_MIN or flat > INSET_FLAT_MIN), round(edge, 3), round(flat, 3)


def _inset_job(job):
    f, path, rect = job
    return (f,) + inset_present(path, rect)


def check_inset_3d(f3d, frames):
    """Check 9 on the PNGs in f3d: [fails], summary.  b5.inset off: no frame shows the panel; on: every frame
    of inset.frames 'full' shows it.  An older text.json (no groups) counts as on."""
    rect = TEXT["inset"]["rect"]
    want_on = on("b5.inset")
    full = TEXT["inset"]["frames"]["full"]
    fails, seen, worst = [], [], {"edge": 0.0, "flat": 0.0}
    if not f3d.is_dir():
        return [[f"no frames3d folder at {f3d} to check the 3D inset against b5.inset (pass --skip-3d to leave "
                 "this check out)"]], {"checked": 0}
    jobs = []
    for f in frames:
        p = f3d / f"{f:04d}.png"
        if not p.exists():
            fails.append([f, "frames3d PNG missing"])
        elif not want_on or full[0] <= f <= full[1]:
            jobs.append((f, str(p), rect))
    from multiprocessing import Pool
    with Pool(4) as pool:
        sig = pool.map(_inset_job, jobs, chunksize=8)
    for f, pres, edge, flat in sig:
        if pres:
            seen.append(f)
        if not want_on:
            worst = {"edge": max(worst["edge"], edge), "flat": max(worst["flat"], flat)}
            if pres:
                fails.append([f, f"underside panel in frames3d while b5.inset is off (edge {edge}, flat {flat}): "
                                 "frames3d still holds 3D layer 06; stack it without 06 (HOW_TO_EDIT_TEXT.md section 4)"])
        elif not pres:
            fails.append([f, f"b5.inset is on but frames3d shows no underside panel (edge {edge}, flat {flat}): "
                             "frames3d was built without 3D layer 06"])
    summ = {"checked": len(frames), "b5_inset": "on" if want_on else "off", "rect": rect,
            "frames_with_panel": [seen[0], seen[-1], len(seen)] if seen else [],
            "thresholds": {"edge_gt": INSET_EDGE_MIN, "flat_gt": INSET_FLAT_MIN}}
    if not want_on:
        summ["max_signature_seen"] = worst
    return fails, summ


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


def check_air_arrow(out, lay):
    """Check 10: [fails], summary. The label is rasterised at the position compose.py gives it on each frame
    (arrow midpoint from <out>/meta + layout.json air_label dx/dy, clamped to the margins the same way)."""
    from scipy.ndimage import distance_transform_edt
    air = lay.get("air_label")
    if not ARROW_PNG.is_dir():
        return [], {"skipped": f"no {ARROW_PNG} (the 3D arrow layer) next to this render"}
    if not air:
        return [], {"skipped": "layout.json has no air_label (label off)"}
    import compose as C
    from PIL import ImageDraw
    e = C.EL.get("b2.air_label")
    if e is None:
        return [], {"skipped": "b2.air_label is not in text.json"}
    fails, gaps, n = [], {}, 0
    for fs, boxes in lay["frames"].items():
        f = int(fs)
        if not any(b[0] == "b2.air_label" and b[6] > 0.003 for b in boxes):
            continue
        ap, mt = ARROW_PNG / f"{f:04d}.png", out / "meta" / f"{f:04d}.json"
        if not ap.exists() or not mt.exists():
            continue
        am = np.asarray(Image.open(ap))[..., 3] > ARROW_ALPHA_MIN
        if not am.any():
            continue
        ax, ay = json.load(open(mt))["arrow"]["mid"][:2]
        x0 = min(max(ax + air["dx"], M + 2), W - M - 2 - air["w"])
        y0 = min(max(ay + air["dy"], M + 2), H - M - 2 - air["h"])
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        C.draw_text(ImageDraw.Draw(im), e["text"], e["size_px"], x0, y0, x0 + air["w"], 1.0)
        lm = np.asarray(im)[..., 3] > ARROW_ALPHA_MIN
        ys, xs = np.nonzero(lm)
        pad = AIR_GAP_MIN_PX + 40
        cx0, cy0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
        cx1, cy1 = min(W, xs.max() + pad + 1), min(H, ys.max() + pad + 1)
        sub = am[cy0:cy1, cx0:cx1]
        g = float(distance_transform_edt(~sub)[lm[cy0:cy1, cx0:cx1]].min()) if sub.any() else float(pad)
        n += 1
        gaps[f] = round(g, 1)
        if g < AIR_GAP_MIN_PX:
            fails.append([f, "b2.air_label", round(g, 1)])
    worst = sorted(gaps.items(), key=lambda kv: kv[1])[:5]
    return fails, {"frames_checked": n, "min_gap_px": worst[0][1] if worst else None, "closest_frames": worst,
                   "gap_min_px": AIR_GAP_MIN_PX, "alpha_gt": ARROW_ALPHA_MIN, "arrow_layer": str(ARROW_PNG)}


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


def inset_only(out):
    """--inset-only: check 9 alone on <out>/frames3d, for every frame of the video."""
    fails, summ = check_inset_3d(out / "frames3d", list(range(STYLE["canvas"]["frames"])))
    print(f"inset_3d on {out / 'frames3d'}: {summ}")
    for x in fails[:10]:
        print("  FAIL", x)
    print("PASS" if not fails else f"FAIL ({len(fails)} frames)")
    sys.exit(0 if not fails else 1)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0])
    if "--inset-only" in sys.argv:
        inset_only(out)
    lay = json.load(open(out / "layout.json"))
    frames = sorted(int(k) for k in lay["frames"])
    st = disk(DILATE)
    fails = {"car": [], "margin": [], "band": [], "overlap": [], "hold": [], "missing_mask": [], "switched_off": [],
             "not_drawn": [], "inset_3d": [], "air_arrow": []}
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
            if _match(OFF_IDS, eid):
                fails["switched_off"].append([f, eid])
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
    cards = [e["id"] for e in TEXT["elements"]] + (["b4.readout.line"] if on("b4.readout") else [])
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
    # drawn: each id (or id pattern) of a group that is on has a visible box somewhere
    for g, ids in ON_IDS.items():
        for i in ids:
            if not any(_match([i], eid) and max(al.values()) > 0.003 for eid, al in alpha.items() if al):
                fails["not_drawn"].append([g, i])
    # the inset while its group is off: never visible in text.json (car.html follows that window)
    if GROUPS is not None and not on("b5.inset"):
        fr = TEXT["inset"]["frames"]
        if any(fr[k][0] <= fr[k][1] and fr[k][1] >= 0 for k in ("fade_in", "full", "fade_out")):
            fails["switched_off"].append(["text.json inset.frames is visible while b5.inset is off", fr])
    # check 10: the 'Air' label's ink keeps AIR_GAP_MIN_PX from the drawn 3D arrow (layer 04_arrow pixels)
    fails["air_arrow"], air_summary = check_air_arrow(out, lay)
    # check 9: the 3D underside panel in frames3d agrees with b5.inset (pixels, not text.json)
    inset_summary = {"skipped": "--skip-3d"}
    if "--skip-3d" not in sys.argv:
        fails["inset_3d"], inset_summary = check_inset_3d(out / "frames3d", frames)
    res = {
        "frames_checked": len(frames), "dilate_px": DILATE, "margin_px": M, "stroke_px": STROKE,
        "inset_3d": inset_summary,
        "air_arrow": air_summary,
        "fail_counts": {k: len(v) for k, v in fails.items()},
        "fails_sample": {k: v[:20] for k, v in fails.items()},
        "min_clearance_px": {k: round(v, 1) for k, v in sorted(min_clear.items(), key=lambda kv: kv[1])},
        "hold": holds, "full_at_first_frame_fail": start_fail,
        "bbox_touch_without_pixel_overlap": sorted(" / ".join(p) for p in bbox_only),
        "groups_off": sorted(g for g, v in (GROUPS or {}).items() if not v["enabled"]),
        "groups_on": sorted(ON_IDS),
    }
    json.dump(res, open(out / "layout_check.json", "w"), indent=1)
    ok = all(len(v) == 0 for v in fails.values()) and not start_fail
    print(f"frames {len(frames)}  fails {res['fail_counts']}  start-fails {len(start_fail)}")
    worst = list(res["min_clearance_px"].items())[:6]
    print("closest to the car (px):", worst)
    print("Air label to the drawn arrow (check 10):", {k: air_summary.get(k) for k in ("frames_checked", "min_gap_px",
                                                                                      "closest_frames", "skipped") if k in air_summary})
    short = sorted(holds.items(), key=lambda kv: kv[1]["frames"])[:5]
    print("shortest holds:", [(k, v["seconds"]) for k, v in short])
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)



if __name__ == "__main__":
    main()
