# Text inputs (from a 3D render)

Made by `render/make_text_inputs.py` from `final_smoke`: what `compose.py --layers` and `--cards` read from a
render folder, without the 3D frames. Use this folder as `<render>` to re-render the text layers:

    (cd render && python3 compose.py text_inputs all --layers ../layers/png --only 10_b1_headline)

- `meta/` (690 files): per frame, the inflow arrow's screen position (the Air label follows it) and the
  inset rectangle (its outline follows it); fields frame, arrow, inset, cp_mix of capture.mjs's meta.
- `masks/` (90 files, frames 86-175): the car silhouette (1-bit, = mask > 127) on the
  Air label's frames, to keep the label clear of the car.
- `scene_info.json`: the tracer and pressure colours of the two legends.

Valid while the 3D picture is unchanged (camera, arrow, inset, colours, B2 timing). After a 3D change, make a
new render with capture.mjs and run make_text_inputs.py on it.
