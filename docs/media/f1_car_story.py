"""
Storyboard for the F1-style car video (LinkedIn, 4:5, 23.5 s).

    python3 tools/record_video.py docs/media/f1_car_story.py -o f1_car.mp4
    python3 tools/record_video.py docs/media/f1_car_story.py --case short.json --stills   # framing check

The case is the sample car (samples/stl/tunnel_car.stl) standing on the
rolling road at Re 1,000 on its 2 m width, the highest this grid holds
stably (a variant of the car diverged at Re 2,000).  There the car makes
lift, not downforce: it wraps itself in slow air, 0.2 m deep over the
cockpit and 0.7 m over the engine cover, and its rear wing is fed at a
quarter of road speed, so the wings barely work.  That is the story.  Every
number on the car beats comes from this run (``f1_car_run.json``; the
claims about the flow are checked on ``f1_car_field.bin``).  The run is a uniform grid: refinement near the body
cannot be used with a body on the floor, so the validation cards quote the
sphere benchmark that ``python3 tools/validate_refinement.py`` reproduces,
and say so.
"""

CASE = {
    "mode": "3d", "shape": "mesh", "stl": "../../samples/stl/tunnel_car.stl",
    "mesh_orient": "none", "mesh_size": 40, "wall_bc": "road",
    "nx": 384, "ny": 80, "nz": 128,
    "re": 1000, "u0": 0.1, "collision": "regularized", "les": True,
    "steps": 5000,
}

# The car stands on the floor, centred at x = 1/3 of the tunnel: it spans
# x 0.18-0.47, y 0-0.23 and z 0.34-0.65 (its rear wing is at x 0.45).
HERO = {"yaw": -0.62, "pitch": 0.30, "zoom": 3.3, "target": [0.33, 0.11, 0.5]}

TOP = ('<div class="top"><div class="panel"><div class="kicker">{kicker}</div>'
       '<h1 class="headline">{headline}</h1></div></div>')
CAPTION = '<div class="bottom"><div class="panel caption">{text}</div></div>'
SPHERE = "Refinement check · sphere at Re 100"
# points at the rear wing's main plane in the rear-wing beat (its camera barely
# moves; the spot was read off a --stills frame)
WING_TAG = ('<div style="position:absolute;left:420px;top:430px;width:250px;display:flex;'
            'flex-direction:column;align-items:center">'
            '<div class="panel" style="padding:14px 30px 16px;border-radius:24px;'
            'font:700 38px/1.1 Inter,sans-serif;white-space:nowrap">Rear wing</div>'
            '<div style="width:6px;height:80px;background:var(--ink)"></div>'
            '<div style="width:0;height:0;border-left:16px solid transparent;'
            'border-right:16px solid transparent;border-top:22px solid var(--ink)"></div></div>')

STORYBOARD = {
    "case": CASE,
    "preroll": 14.0,
    "values": {
        "repo": "github.com/Nathan-W123/Aero",
        "cells": "3.9 M",
        "err_chart": bar_chart([("Coarse grid", 6.4, "+6.4%", False),
                                ("Refined near the body", 0.3, "+0.3%", True)]),
        # time a step against the coarse grid: 20x and 31x in refine3d's timing table, 39x on
        # the last 4-core rerun of tools/validate_refinement.py (which printed 5.3x refined)
        "cost_chart": bar_chart([("Refine the whole tunnel", 30, "20–40×", False),
                                 ("Refine near the body", 6, "5–7×", True)]),
    },
    "beats": [
        # 0-3 s: the car with the flow already formed, headline over it
        {"duration": 3.0, "view": "smoke",
         "camera": {"from": HERO, "to": {"yaw": -0.42}},
         "overlay": TOP.format(kicker="Aero · built from scratch",
                               headline="My F1 car makes lift, not downforce")},
        # 3-5.5 s: the numbers
        {"duration": 2.5, "view": "smoke",
         "camera": {"to": {"yaw": -0.22, "zoom": 3.5}},
         "overlay": '<div class="bottom"><div class="row">'
                    '<div class="panel chip"><span class="label">Drag, C<sub>d</sub></span>'
                    '<span class="value">{{cd:.2f}}<small>±&#8202;{{cd_sem95:.2f}}</small></span></div>'
                    '<div class="panel chip"><span class="label">Lift, C<sub>l</sub></span>'
                    '<span class="value">{{cl:+.2f}}<small>±&#8202;{{cl_sem95:.2f}}</small></span></div>'
                    '</div></div>'},
        # 5.5-8.5 s: why: the slow air the car wraps itself in, from the side
        {"duration": 3.0, "view": "wake", "replay": [0.4, 1.0],
         "camera": {"from": {"yaw": -0.05, "pitch": 0.18, "zoom": 3.5, "target": [0.34, 0.13, 0.5]},
                    "to": {"yaw": 0.08}},
         "overlay": CAPTION.format(text="Why? At Re 1,000 the car wraps itself in slow air (orange)")},
        # 8.5-11.5 s: the rear wing in it
        {"duration": 3.0, "view": "wake", "replay": "last",
         "camera": {"from": {"yaw": 1.05, "pitch": 0.24, "zoom": 4.4, "target": [0.45, 0.17, 0.5]},
                    "to": {"yaw": 0.90}},
         "overlay": WING_TAG + CAPTION.format(text="Its rear wing gets air at a quarter of road speed, "
                                                   "so it barely works")},
        # 11.5-14 s: what a real car has
        {"duration": 2.5, "view": "vorticity", "replay": "last",
         "camera": {"from": {"yaw": -0.45, "pitch": 0.45, "zoom": 2.8, "target": [0.34, 0.11, 0.5]},
                    "to": {"yaw": -0.25}},
         "overlay": CAPTION.format(text="At a real F1 car's Re ~10 million, these layers are centimetres thin")},
        # 14-16 s: what the run was
        {"duration": 2.0, "view": "smoke",
         "camera": {"from": {"yaw": -0.35, "pitch": 0.75, "zoom": 2.6, "target": [0.36, 0.10, 0.5]},
                    "to": {"yaw": -0.2}},
         "overlay": CAPTION.format(text="{{cells}} cells · rolling road · {{steps_run:,}} steps<br>"
                                        "{{minutes:.0f}} min on 4 CPU cores · Python + Numba")},
        # 16-18.5 s: does refining only near the body hold up?
        {"duration": 2.5, "view": None,
         "overlay": f'<div class="card"><div class="kicker">{SPHERE}</div>'
                    '<h1 class="headline">Refining only near the body: drag within 0.3%</h1>'
                    '{{err_chart}}'
                    '<div class="caption muted">Drag error against refining the whole tunnel</div></div>'},
        # 18.5-21 s: at what cost
        {"duration": 2.5, "view": None,
         "overlay": f'<div class="card"><div class="kicker">{SPHERE}</div>'
                    '<h1 class="headline">4–7× cheaper than refining everywhere</h1>'
                    '{{cost_chart}}'
                    '<div class="caption muted">Time a step takes, against the coarse grid</div></div>'},
        # 21-23.5 s: end card
        {"duration": 2.5, "view": None,
         "overlay": '<div class="card center"><div class="brand">Aero</div><div class="rule"></div>'
                    '<div class="tagline">A wind tunnel written from scratch</div>'
                    '<div class="repo">{{repo}}</div></div>'},
    ],
}
