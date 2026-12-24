"""Label the voxel overlay still (galaxy text style, same as compose.py).

    python3 compose_voxel.py <render png> <render json> <out png>

The render (voxshot.mjs -> car.html window.renderVoxel) shows the smooth mesh, the run's solid
cells that touch fluid (one wire cube per cell) and the Bouzidi wall points.  Every number here
is read from a file: the cell size from ../assets/scene.json (cell_m), the mesh spacing from
../assets/car_meta.json (mesh_spacing_m), the cube and wall-point counts from the lengths of
voxels_surface.f32 / wall_points.f32 (as the page reports them).  The wording is ../edit/copy.json
(entries voxel.*), filled with numbers.json displays through compose.copy_text.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compose as C  # noqa: E402

ASSETS = C.ASSETS


def main():
    src, meta_p, out = sys.argv[1:4]
    meta = json.load(open(meta_p))
    scene = json.load(open(ASSETS / "scene.json"))
    car = json.load(open(ASSETS / "car_meta.json"))
    cell_mm = round(scene["cell_m"] * 1000)
    mesh_mm = round(car["mesh_spacing_m"] * 1000)
    nvox = (ASSETS / "voxels_surface.f32").stat().st_size // 12
    nwall = (ASSETS / "wall_points.f32").stat().st_size // 12
    assert nvox == meta["n_voxels"] and nwall == meta["n_wall_points"], "page and files disagree"
    assert abs(meta["cell_m"] - scene["cell_m"]) < 1e-9
    # the displays come from numbers.json (fix N8); check they agree with the files read here
    NV = C.NUMS
    assert NV["voxel.surface_cells"]["value"] == nvox and NV["voxel.wall_points"]["value"] == nwall
    assert NV["voxel.cell_mm"]["display"] == f"{cell_mm} mm" and NV["voxel.mesh_mm"]["display"] == f"{mesh_mm} mm"
    wall_med = NV["voxel.wall_point_median_mm"]["display"]
    sub = int(meta.get("wall_point_subsample", 1))

    im = Image.open(src).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    M = C.M
    # top band
    C.draw_text(d, C.copy_text("voxel.title"), 58, M, 64, 1016, 1.0)
    C.draw_text(d, C.copy_text("voxel.subtitle"), 38, M, 146, 1016, 1.0)

    # dimension bracket on one cube: its edge along x on the top face nearest the camera
    cs = meta["label_cube_corners_px"]          # order: sx, sy, sz in (-1, 1) nested loops
    idx = lambda sx, sy, sz: (0 if sx < 0 else 4) + (0 if sy < 0 else 2) + (0 if sz < 0 else 1)
    # the x-edge of the top face nearer the camera (+z side faces the hero camera)
    p0, p1 = cs[idx(-1, 1, 1)][:2], cs[idx(1, 1, 1)][:2]
    if p0[0] > p1[0]:
        p0, p1 = p1, p0
    # offset the bracket away from the cube (perpendicular, upwards on screen)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = max(1e-6, (dx * dx + dy * dy) ** 0.5)
    nx, ny = dy / L, -dx / L
    if ny > 0:
        nx, ny = -nx, -ny
    off = 16
    a0 = (p0[0] + nx * off, p0[1] + ny * off)
    a1 = (p1[0] + nx * off, p1[1] + ny * off)
    for w, col in ((6, (0, 0, 0, 255)), (2, (255, 255, 255, 255))):
        d.line([a0, a1], fill=col, width=w)
        for q, p in ((a0, p0), (a1, p1)):
            d.line([q, (q[0] - nx * 10, q[1] - ny * 10)], fill=col, width=w)
    # cube highlight
    d.polygon([tuple(cs[idx(-1, 1, -1)][:2]), tuple(cs[idx(1, 1, -1)][:2]), tuple(cs[idx(1, 1, 1)][:2]), tuple(cs[idx(-1, 1, 1)][:2])],
              outline=(255, 255, 255, 255), fill=(255, 255, 255, 120))
    # label just above the bracket, two lines so it fits left of the front tyre, short leader (V18)
    lab = C.copy_text("voxel.cell_label")
    LSZ = 40
    lw, lh = C.block_size(lab, LSZ)
    mid = ((a0[0] + a1[0]) / 2, (a0[1] + a1[1]) / 2)
    lx = M
    ly = mid[1] - lh - 70
    bb = C.draw_text(d, lab, LSZ, lx, ly, lx + lw, 1.0)
    lead_start = (mid[0] + nx * 4, bb[3] + 6)
    for w, col in ((5, (0, 0, 0, 255)), (2, (255, 255, 255, 255))):
        d.line([lead_start, (mid[0] + nx * 4, mid[1] + ny * 4)], fill=col, width=w)

    # legend, bottom band
    rows = [
        ("cube", C.copy_text("voxel.legend_cubes")),
        ("dot", C.copy_text("voxel.legend_wall_points")
         + (C.copy_text("voxel.legend_wall_points_subsample", subsample=f"{sub}") if sub > 1 else "")),
        ("mesh", C.copy_text("voxel.legend_mesh")),
        ("none", C.copy_text("voxel.legend_wall_note")),
    ]
    y = 1286 - 44 * len(rows) + 2
    for kind, txt in rows:
        cx, cy = M + 14, y + 20
        if kind == "cube":
            d.rectangle([cx - 12, cy - 12, cx + 12, cy + 12], outline=(0x7f, 0xd8, 0xff, 255), width=2, fill=(0x4c, 0xc9, 0xff, 50))
        elif kind == "dot":
            d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(0xff, 0xd1, 0x66, 255), outline=(0, 0, 0, 255), width=1)
        elif kind == "mesh":
            d.rounded_rectangle([cx - 12, cy - 12, cx + 12, cy + 12], radius=6, fill=(0x30, 0x34, 0x3c, 255), outline=(200, 205, 215, 255), width=2)
        C.draw_text(d, txt, 32, M + 44, y, 1016, 1.0)
        y += 44
    Image.alpha_composite(im, layer).convert("RGB").save(out)
    print(f"wrote {out}: cell {cell_mm} mm, mesh {mesh_mm} mm, cubes {nvox}, wall points {nwall}")


if __name__ == "__main__":
    main()
