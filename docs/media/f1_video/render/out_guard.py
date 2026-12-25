"""Refuse output folders that would write into a frozen reference or through a symlink.

    from out_guard import check_out_dir, safe_save
    d = check_out_dir(path, what="frames3d")      # SystemExit with the reason, or the absolute path
    safe_save(pil_image, d / "0000.png", ...)     # writes <name>.tmp then renames it over <name>

Used by render/stack_smoke_3d.py and layers/stack.py (--write-3d, --write-all). A folder is refused when:
  * it, or any folder above it, is a symlink (a link the pipeline folder itself sits under, such as
    macOS /tmp -> /private/tmp, is allowed);
  * its real path lies inside a frozen folder: video_ref next to the pipeline folder, the posted
    Size 40 / Size 30 runs (car2/runs/s40_re2750, s30_re2750), or a folder in $AERO_FROZEN
    (os.pathsep-separated, for tests);
  * it already holds a symlink (a file written to that name would go to the link's target).
safe_save renames a finished temporary file over the target, so even a link created after the check
is replaced, never written through.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIDEO = HERE.parent                                   # the pipeline folder (render/, layers/, numbers/, edit/)
BUILD_MACHINE_SCRATCH = Path("/tmp/claude-0/s/085857966881/scratchpad")


def frozen_dirs():
    out = []
    for base in (VIDEO.parent, BUILD_MACHINE_SCRATCH, VIDEO):
        out += [base / "video_ref", base / "car2" / "runs" / "s40_re2750", base / "car2" / "runs" / "s30_re2750"]
    out += [Path(p) for p in os.environ.get("AERO_FROZEN", "").split(os.pathsep) if p]
    seen, res = set(), []
    for p in out:
        r = os.path.realpath(p)
        if r not in seen:
            seen.add(r)
            res.append(r)
    return res


def _inside(path, root):
    path, root = os.path.normpath(path), os.path.normpath(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def check_out_dir(path, what="output folder", links_inside_ok=False):
    """Return the absolute path of `path` if it is safe to write into; raise SystemExit otherwise.
    links_inside_ok: the folder may hold symlinks (a render folder whose meta/, masks/ are links); only
    frames are written into the folder checked without it."""
    ab = os.path.abspath(path)
    real = os.path.realpath(ab)
    video_real = os.path.realpath(VIDEO)
    for fz in frozen_dirs():
        if _inside(real, fz):
            raise SystemExit(f"refused: the {what} {path} resolves to {real}, inside the frozen folder {fz}. "
                             "Write into your own render folder instead (see edit/HOW_TO_EDIT_TEXT.md section 4).")
    c = ab
    while True:
        if os.path.islink(c) and not _inside(video_real, os.path.realpath(c)):
            raise SystemExit(f"refused: the {what} {path} goes through the symlink {c} -> {os.readlink(c)}. "
                             f"Remove the link (rm {c}) and run again; the folder is then made as a real folder.")
        parent = os.path.dirname(c)
        if parent == c:
            break
        c = parent
    if os.path.isdir(ab) and not links_inside_ok:
        with os.scandir(ab) as it:
            links = [e.name for e in it if e.is_symlink()]
        if links:
            raise SystemExit(f"refused: the {what} {path} holds {len(links)} symlink(s) (e.g. {links[0]}); a frame "
                             "written there would go to the link's target. Empty the folder first.")
    return Path(ab)


def safe_save(img, dst, **kw):
    """Save a PIL image to dst through a temporary file in the same folder, then rename it over dst."""
    dst = Path(dst)
    tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
    img.save(tmp, format="PNG", **kw)
    os.replace(tmp, dst)
