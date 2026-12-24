#!/usr/bin/env python3
"""Write ../layers/layers_3d.json: the 3D layers of the video (order, span, how the alpha was obtained,
the command that re-renders each one, measured seconds per frame) plus the stack check.

Reads ../layers/logs/pass_<name>.json (written by capture_layers.mjs) and, if present,
../layers/logs/stack_3d_all.json (written by stack_3d.py --json).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.dirname(HERE)
LAYERS = os.path.join(VIDEO, "layers")
LOGS = os.path.join(LAYERS, "logs")
PNG = os.path.join(LAYERS, "png")
CMD = "cd render && node capture_layers.mjs {p} span"        # paths in the JSON: relative to the pipeline folder

COMMON = ("Rendered by car.html?layer=<page layer> in headless Chromium (SwiftShader WebGL2, 4x MSAA), same "
          "camera, lights, environment, sRGB output and draw order as the full frame; read with gl.readPixels "
          "(premultiplied RGBA8) and converted by layer_matte.py.")

LAYER_DEFS = [
    {"name": "01_background_road", "pass": "background_road", "in_stack": True,
     "contents": "Opaque: background colour #0d1117 plus the rolling-road belt (lit pool, seams, grain, fade into the "
                 "background). No contact shadow, no car.",
     "method": "Opaque layer (alpha 255). The belt is drawn with the road shader minus its one shadow line "
               "(`road *= mix(0.10, 1.0, sh);`): same uniforms object, vertex shader and draw as the full frame, "
               "over the same opaque clear."},
    {"name": "02_road_shadow", "pass": "road_shadow", "in_stack": True,
     "contents": "The car's baked contact shadow on the belt, as a black layer.",
     "method": "Two opaque renders per frame in one page: the belt without the shadow line (N, = layer 01) and the "
               "unmodified belt of the full frame (F). Colour black; alpha = the integer a in 0..255 that makes "
               "round(N (1 - a/255)) closest to F on all three channels (least-squares start, then the best of a-2..a+2). "
               "Black 'over' multiplies by (1 - a), the same multiply the shader applies (mix(0.10, 1, sh), then the "
               "fade into the background). Measured fit error over all 690 frames: max 1 level."},
    {"name": "03_car", "pass": "car", "in_stack": True,
     "contents": "The car exactly as in the video, including the beat-5 gloss -> pressure-colour ramp (cp_mix 408-420 in, "
                 "540-552 out).",
     "method": "Transparent canvas (alpha: true, cleared to 0,0,0,0). The belt is drawn depth-only (colorWrite false, "
               "same program) so it cuts the tyre contact caps exactly as in the full frame; then the car. The car is "
               "opaque, so the resolved canvas is premultiplied colour Cp and coverage A: alpha = A, "
               "colour = round(255 Cp / A)."},
    {"name": "04_arrow", "pass": "arrow", "in_stack": True,
     "contents": "The beat-2 inflow arrow (3D, with its card fade as opacity). Never overlaps the car.",
     "method": "Transparent canvas; belt and car depth-only; the arrow's MeshStandardMaterial uses Normal blending "
               "(SRC_ALPHA, ONE_MINUS_SRC_ALPHA; alpha ONE, ONE_MINUS_SRC_ALPHA), so blended into 0,0,0,0 the canvas "
               "holds (C a, a): alpha = A, colour = round(255 Cp / A)."},
    {"name": "05_fluid", "pass": "fluid", "in_stack": True,
     "contents": "The flow tracers, already held out where the car (and the arrow) hide them, dimmed during the Cp "
                 "beat exactly as in the video.",
     "method": "Tracer ShaderMaterial: CustomBlending, AddEquation, src ONE, dst ONE_MINUS_SRC_ALPHA, fragment output "
               "(vCol a, a), i.e. premultiplied 'over' on colour and alpha. Blended into 0,0,0,0 the canvas holds the "
               "accumulated premultiplied colour and alpha 1 - prod(1 - a_i), which is a Normal straight-alpha layer "
               "after colour = round(255 Cp / A). The page blends the tracers into a 4x MSAA half-float render target "
               "(?fluidfloat=1, read with readLayerFloat16 as 16-bit premultiplied RGBA) instead of the 8-bit canvas, so "
               "Cp / A is not divided out of 8-bit values: at low alpha the colour is the tracer's own colour, not one of "
               "a few rounded greys (alpha = round(255 A), colour = round(255 Cp / A)). Occlusion as in the full frame: "
               "the half-resolution car silhouette "
               "(uCarMask, uOver 1) is rendered by the same code, and the belt, the car and (on its frames) the arrow "
               "are drawn depth-only before the tracers, so the tracers pass and fail the depth test per MSAA sample "
               "exactly as in the full frame."},
    {"name": "06_inset_underside", "pass": "inset", "in_stack": True,
     "contents": "The beat-5 underside view: its 726 x 210 panel at x 64, y 1004 (background fading from #0d1117 to "
                 "#161d27) with the car seen from below in full Cp (faded with the panel).",
     "method": "Transparent canvas cleared to 0,0,0,0, then the full frame's own drawInset (scissored opaque clear + "
               "car). Opaque inside the panel, transparent outside; read as premultiplied and converted like the others "
               "(alpha is 0 or 255)."},
    {"name": "alt_car_gloss", "pass": "car_gloss", "in_stack": False,
     "contents": "ALTERNATE (not in the stack): the car always glossy black (cp mix 0), all frames.",
     "method": "As 03_car with setCarLook(0) on every frame."},
    {"name": "alt_car_cp", "pass": "car_cp", "in_stack": False,
     "contents": "ALTERNATE (not in the stack): the car always pressure-coloured (cp mix 1), all frames.",
     "method": "As 03_car with setCarLook(1) on every frame."},
]


def main():
    out = {
        "canvas": [1080, 1350], "fps": 30, "frames": 690,
        "format": "RGBA PNG, straight (un-premultiplied) alpha, 8-bit sRGB, file name = video frame number %04d.png; "
                  "a layer has files only for its span.",
        "blend": "Normal (straight-alpha over), bottom to top in 'order'.",
        "folder": "layers/png",
        "common_method": COMMON,
        "order_note": ("The order is the GPU's draw order in car.html: belt (opaque, renderOrder -1), car (opaque), "
                       "arrow (transparent, renderOrder 0), tracers (transparent, renderOrder 5), then the inset in its "
                       "own viewport. The tracers are blended over the car with their car holdout baked in, so the "
                       "fluid layer sits ABOVE the car (the first plan had it below). Measured on all 690 frames with "
                       "the same layer files: this order passes on every frame (p99.9 |diff| <= 2, max 49 levels); "
                       "fluid below the car fails on 657 of 690 frames (p99.9 up to 19, max 230). The arrow never "
                       "overlaps the car (min distance about 79 px) and touches the tracers on 11 pixels in 4 frames "
                       "at tracer alpha 1/255, so its place between car and fluid only follows the draw order."),
        "layers": [],
    }
    for d in LAYER_DEFS:
        log_p = os.path.join(LOGS, f"pass_{d['pass']}.json")
        lg = json.load(open(log_p)) if os.path.exists(log_p) else {}
        folder = os.path.join(PNG, d["name"])
        files = sorted(x for x in os.listdir(folder) if x.endswith(".png")) if os.path.isdir(folder) else []
        nums = [int(x[:4]) for x in files]
        e = {
            "name": d["name"],
            "order": int(d["name"][:2]) if d["in_stack"] else None,
            "in_stack": d["in_stack"],
            "span": [min(nums), max(nums)] if nums else None,
            "files": len(files),
            "folder": os.path.relpath(folder, VIDEO),
            "page_layer": lg.get("page_layer"),
            "contents": d["contents"],
            "method": d["method"],
            "command": CMD.format(p=d["pass"]),
            "seconds_per_frame": round(lg["wall_s_per_frame"], 3) if lg else None,
            "seconds_per_frame_note": "wall time per frame of the pass (render + read-back; PNG conversion runs in a "
                                      "parallel worker), page load (~13 s) excluded",
            "pass_wall_s": round(lg["wall_s"], 1) if lg else None,
            "worker_check": lg.get("worker_max"),
        }
        out["layers"].append(e)
    sp = os.path.join(LOGS, "stack_3d_all.json")
    if os.path.exists(sp):
        s = json.load(open(sp))["summary"]
        out["stack_check"] = {
            "reference": "/tmp/claude-0/s/085857966881/scratchpad/video_ref/render/final_v3/frames3d",
            "command": "cd render && python3 stack_3d.py --frames all --workers 3 --json ../layers/logs/stack_3d_all.json",
            **s,
            "halo_note": ("car_edge = 1-px band on both sides of the car silhouette (reference masks/). Split by "
                          "whether the fluid layer has alpha there: without a tracer the car matte is exact (max "
                          "|diff| car_edge_no_fluid_max, signed mean within car_edge_no_fluid_signed_mean_range "
                          "levels: no halo). Where a tracer passes behind the anti-aliased silhouette the GPU blends "
                          "it into only the uncovered MSAA samples of that pixel; two separately resolved layers "
                          "cannot hold that within-pixel correlation, so those pixels come out slightly darker "
                          "(car_edge_with_fluid_signed_mean_range, single pixels up to car_edge_with_fluid_max "
                          "levels). It stays inside the target on every frame (max_px_gt4 pixels > 4 levels per "
                          "frame at most). Away from the car outline (off_car_edge_*: not on or next to a pixel with "
                          "0 < car alpha < 255) the pixels more than 4 levels off are counted separately."),
        }
    out["rerender_all"] = "cd render && ./render_layers_3d.sh"
    with open(os.path.join(LAYERS, "layers_3d.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(os.path.join(LAYERS, "layers_3d.json"))


if __name__ == "__main__":
    main()
