#!/usr/bin/env python3
"""Build the editor timeline of the layered video with OpenTimelineIO and write it in 3 formats.

    <venv with opentimelineio, otio-fcp-adapter, otio-fcpx-xml-adapter>/bin/python make_timeline.py

One timeline "aero_f1", 30 fps, 690 frames (23 s), one video track per in-stack layer of
layers.json, bottom -> top in stacking order (OTIO: the first track of the stack is the bottom one).
Each clip sits at its layer's span and references ../mov/<name>.mov by a RELATIVE path (the
timeline files live in layers/timeline/). A layer with several visible runs (the headline) gets one
clip per run on its track, both cut from the same .mov.

Writes timeline/aero_f1.otio, timeline/aero_f1_premiere.xml (Final Cut Pro 7 XML, which Premiere
imports) and timeline/aero_f1.fcpxml (FCPXML for Final Cut Pro / DaVinci Resolve), then reads each
back with OTIO and checks track order, clip in/out, durations and that every media path resolves.
Results go to timeline/_timeline_check.json, with the stack order and a signature of the layers' spans
(clip_status.layers_signature) so build_layers_json.py can tell whether the timelines are current.
"""
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import opentimelineio as otio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from clip_status import layers_signature          # noqa: E402
TL_DIR = HERE / "timeline"
RATE = 30.0


def rt(frames):
    return otio.opentime.RationalTime(frames, RATE)


def tr(start, dur):
    return otio.opentime.TimeRange(rt(start), rt(dur))


def build():
    man = json.loads((HERE / "layers.json").read_text())
    n = man["frames"]
    layers = sorted([L for L in man["layers"] if L["in_stack"]], key=lambda L: L["order"])
    W, H = man["canvas"]
    sc = {"rate": {"timebase": str(int(RATE)), "ntsc": "FALSE"}, "width": str(W), "height": str(H),
          "anamorphic": "FALSE", "pixelaspectratio": "square", "fielddominance": "none"}
    tl = otio.schema.Timeline(name="aero_f1")
    tl.global_start_time = rt(0)
    # FCP7 XML: sequence frame size (the adapter otherwise writes an empty <format>)
    tl.metadata["fcp_xml"] = {"media": {"video": {"format": {"samplecharacteristics": sc}}}}
    tl.metadata["aero"] = {"canvas": [W, H], "fps": RATE, "frames": n, "blend": "normal (straight alpha)"}
    expect = []
    for L in layers:
        name = L["name"]
        first, last = L["span"]["frames"]
        mov_len = last - first + 1
        url = f"../mov/{name}.mov"
        track = otio.schema.Track(name=name, kind=otio.schema.TrackKind.Video)
        track.metadata["aero"] = {"order": L["order"], "kind": L["kind"], "blend": "normal",
                                  "alpha": "straight", "description": L["description"]}
        pos = 0
        for i, (a, b) in enumerate(L["span"]["visible_runs"]):
            if a > pos:
                track.append(otio.schema.Gap(source_range=tr(0, a - pos)))
            ref = otio.schema.ExternalReference(target_url=url, available_range=tr(0, mov_len))
            ref.name = name
            # FCP7 XML: the file is video only (the adapter otherwise flags an audio stream), W x H
            ref.metadata["fcp_xml"] = {"media": {"video": {"samplecharacteristics": sc}}}
            cname = name if len(L["span"]["visible_runs"]) == 1 else f"{name} ({i + 1})"
            clip = otio.schema.Clip(name=cname, media_reference=ref, source_range=tr(a - first, b - a + 1))
            clip.metadata["fcp_xml"] = {"alphatype": "straight"}          # FCP7 XML clipitem alpha
            track.append(clip)
            expect.append({"track": name, "clip": cname, "record_in": a, "record_out_excl": b + 1,
                           "source_in": a - first, "duration": b - a + 1, "url": url})
            pos = b + 1
        if pos < n:
            track.append(otio.schema.Gap(source_range=tr(0, n - pos)))
        tl.tracks.append(track)
    return tl, layers, expect, n


def check(path, adapter, layers, expect, n):
    tl = otio.adapters.read_from_file(str(path), adapter_name=adapter)
    vt = [t for t in tl.video_tracks()]
    res = {"file": path.name, "adapter": adapter, "video_tracks": len(vt), "problems": []}
    if adapter == "fcpx_xml":
        # otio-fcpx-xml-adapter 1.0.0 reads the lanes back sorted as strings ("1", "10", "11", ..., "2"):
        # a reader bug, the file has lanes 1..22 in stacking order (checked on the XML in fcpxml_lanes).
        res["reader_track_names_as_read"] = [t.name for t in vt]
        vt = sorted(vt, key=lambda t: int(t.name))
        res["note"] = ("tracks re-sorted by integer lane number before the check (the adapter's reader "
                       "sorts lane numbers as strings)")
    names_expected = [L["name"] for L in layers]
    # track names as read back (adapters may not keep them all); use clip media names otherwise
    got_order = []
    for t in vt:
        clips = [c for c in t.find_clips()]
        got_order.append(os.path.basename(clips[0].media_reference.target_url).rsplit(".", 1)[0] if clips else None)
    res["track_order_bottom_to_top"] = got_order
    if got_order != names_expected:
        res["problems"].append(f"track order {got_order} != {names_expected}")
    dur = tl.duration()
    res["duration_frames"] = dur.to_frames()
    if round(dur.value_rescaled_to(RATE)) != n:
        res["problems"].append(f"timeline duration {dur} != {n} frames")
    got = []
    for t in vt:
        for c in t.find_clips():
            rng = c.trimmed_range_in_parent()
            url = c.media_reference.target_url
            resolved = (path.parent / url.replace("file://", "")).resolve() if not url.startswith("file:///") \
                else Path(url[len("file://"):])
            got.append({"track_media": os.path.basename(url), "record_in": round(rng.start_time.value_rescaled_to(RATE)),
                        "record_out_excl": round(rng.end_time_exclusive().value_rescaled_to(RATE)),
                        "source_in": round(c.source_range.start_time.value_rescaled_to(RATE)),
                        "duration": round(c.source_range.duration.value_rescaled_to(RATE)),
                        "url": url, "resolves": resolved.exists(), "resolved": str(resolved),
                        "rate": c.source_range.duration.rate})
    res["clips"] = len(got)
    if len(got) != len(expect):
        res["problems"].append(f"{len(got)} clips, expected {len(expect)}")
    for e, g in zip(expect, got):
        for k in ("record_in", "record_out_excl", "source_in", "duration"):
            if e[k] != g[k]:
                res["problems"].append(f"{e['clip']}: {k} {g[k]} != {e[k]}")
        if os.path.basename(e["url"]) != g["track_media"]:
            res["problems"].append(f"{e['clip']}: media {g['track_media']}")
        if not g["resolves"]:
            res["problems"].append(f"{e['clip']}: media path {g['url']} does not resolve ({g['resolved']})")
    res["media_urls_sample"] = sorted(set(g["url"] for g in got))[:3]
    res["all_media_resolve"] = all(g["resolves"] for g in got)
    res["ok"] = not res["problems"]
    return res


def fix_fcpxml(path, W, H):
    """The FCPXML adapter names the format from ffprobe ('FFVideoFormat1080x1350p30', not a name Final
    Cut knows) and writes no frame size. Give every <format> the real size and the Rec. 709 colour
    space instead of a name."""
    tree = ET.parse(path)
    root = tree.getroot()
    fixed = []
    for f in root.iter("format"):
        old = f.get("name")
        if old and not old.startswith(("FFVideoFormat720p", "FFVideoFormat1080p", "FFVideoFormat2160p")):
            del f.attrib["name"]
        f.set("width", str(W))
        f.set("height", str(H))
        f.set("colorSpace", "1-1-1 (Rec. 709)")
        fixed.append({"id": f.get("id"), "old_name": old, **f.attrib})
    text = ET.tostring(root, encoding="unicode")
    path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + text + "\n")
    return fixed


def fcpxml_lanes(path, layers, expect):
    """Check the FCPXML itself: the background clip on the spine, every other layer connected to it on
    lane = its position in the stack (1, 2, ...), offsets/starts/durations in frames as expected."""
    from fractions import Fraction
    root = ET.parse(path).getroot()
    src = {a.get("id"): a.get("src") for a in root.iter("asset")}
    fr = lambda t: round(Fraction((t or "0s").rstrip("s")) * int(RATE))
    spine = next(root.iter("spine"))
    base = [c for c in spine if c.tag in ("clip", "asset-clip")]
    problems = []
    rows = []
    if len(base) != 1:
        problems.append(f"{len(base)} clips on the spine, expected 1")
    b = base[0]
    lane_of = {L["name"]: i for i, L in enumerate(layers)}
    items = [(b, 0)] + [(c, int(c.get("lane"))) for c in b if c.get("lane") is not None]
    for el, lane in items:
        v = el.find("video") if el.tag == "clip" else el
        name = Path(src[v.get("ref")]).stem
        rec_in = fr(el.get("offset"))
        dur = fr(el.get("duration"))
        start = fr(el.get("start"))
        rows.append({"name": el.get("name"), "media": name, "lane": lane, "record_in": rec_in,
                     "duration": dur, "source_in": start})
        if lane != lane_of[name]:
            problems.append(f"{el.get('name')}: lane {lane}, expected {lane_of[name]}")
    exp = sorted((e["record_in"], e["duration"], e["source_in"], Path(e["url"]).stem) for e in expect)
    got = sorted((r["record_in"], r["duration"], r["source_in"], r["media"]) for r in rows)
    if exp != got:
        problems.append("clip timings differ: " + str([g for g in got if g not in exp][:3]))
    return {"lanes_bottom_to_top": [r["media"] for r in sorted(rows, key=lambda r: r["lane"])],
            "clips": len(rows), "problems": problems, "ok": not problems}


def xml_parse(path):
    root = ET.parse(path).getroot()
    return {"root": root.tag, "version": root.get("version"), "elements": sum(1 for _ in root.iter())}


def main():
    TL_DIR.mkdir(exist_ok=True)
    os.chdir(TL_DIR)            # the FCPXML adapter probes the media by the relative path
    tl, layers, expect, n = build()
    man = json.loads((HERE / "layers.json").read_text())
    W, H = man["canvas"]
    out = {"otio_version": otio.__version__, "adapters": otio.adapters.available_adapter_names(),
           "cut": man.get("cut"), "stack_order_bottom_to_top": [L["name"] for L in layers],
           "layers_signature": layers_signature(man["layers"]), "files": []}
    targets = [("aero_f1.otio", "otio_json"), ("aero_f1_premiere.xml", "fcp_xml"), ("aero_f1.fcpxml", "fcpx_xml")]
    for fname, adapter in targets:
        p = TL_DIR / fname
        otio.adapters.write_to_file(tl, str(p), adapter_name=adapter)
        fixed = fix_fcpxml(p, W, H) if adapter == "fcpx_xml" else None
        r = check(p, adapter, layers, expect, n)
        if fixed is not None:
            r["format_fix"] = fixed
            r["fcpxml_lanes"] = fcpxml_lanes(p, layers, expect)
            if not r["fcpxml_lanes"]["ok"]:
                r["problems"] += r["fcpxml_lanes"]["problems"]
                r["ok"] = False
        if p.suffix in (".xml", ".fcpxml"):
            r["xml"] = xml_parse(p)
        r["bytes"] = p.stat().st_size
        out["files"].append(r)
        print(f"{fname:<22} {adapter:<10} tracks {r['video_tracks']} clips {r['clips']} duration {r['duration_frames']} "
              f"media resolve {r['all_media_resolve']} -> {'OK' if r['ok'] else 'PROBLEMS: ' + '; '.join(r['problems'][:5])}")
    out["ok"] = all(f["ok"] for f in out["files"])
    (TL_DIR / "_timeline_check.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if all(f["ok"] for f in out["files"]) else 1


if __name__ == "__main__":
    sys.exit(main())
