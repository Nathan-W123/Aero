#!/usr/bin/env bash
# Build every deliverable of the approved cut, in order; each step is checked before the next one runs.
#
#   ./build_deliverables.sh [--dry-run] [--render NAME] [--skip STEP,...] [--restack]
#                           [--part-mib N] [--no-rgba-check] [--workers N]
#
# Run it from anywhere; it works in the folder it sits in (the pipeline folder: render/, layers/, numbers/,
# edit/). Run it only after the stills / preview of render/<NAME> are approved: it encodes the MP4s from that
# render and rebuilds the editors' package around it. It never re-renders 3D layers and changes no wording.
#
# Steps (names for --skip):
#   preflight  tools, inputs, output folders (no symlink, nothing inside video_ref), the cut       [always]
#   text       edit/apply_wording.py --check: the text layers are current with edit/copy.json     (read only)
#   layers     layers/build_layers_json.py: layers.json from the PNG layers as they are now
#   fresh      render/<NAME>/frames3d is the stack of today's in-stack 3D layers (order and file times);
#              stale -> stop, or with --restack: stack_smoke_3d.py + compose.py (the picture changes:
#              look at new stills before you use the result)
#   layout     render/check_layout.py <NAME>: every layout check on all 690 frames               (read only)
#   stack_png  layers/stack.py: the PNG layers stacked = render/<NAME>/frames on every frame     (writes stack_check.json)
#   encode     render/encode.sh: layers/aero_f1_4x5.mp4 (from frames/) and aero_f1_4x5_no_text.mp4 (from
#              frames3d/); ffprobe (690 frames, 1080x1350, 30 fps, tagged BT.709 limited range) and RGB PSNR
#              against the PNG frames, decoded as the tags say
#   movs       layers/clip_status.py lists the clips that are missing or older than their PNGs (05_smoke and
#              the re-rendered text layers included) -> layers/make_movs.py --only <them>; then none may be left
#   timelines  layers/make_timeline.py with the OTIO venv: Premiere XML, FCPXML, OTIO, read back and checked
#   stack_mov  layers/stack.py --source mov (rgba64, and rgba unless --no-rgba-check): the clips stacked = frames
#   abs_test   layers/test_make_absolute.py: make_absolute.py on the download layout
#   readme     layers/build_layers_json.py again (it copies the checks just made), build_readme_editing.py;
#              then layers.json package_status must be all current and README must not say "Not rebuilt yet"
#   zip        layers/make_zip.py, then layers/verify_zip.py (members, sizes, CRCs vs the files and layers.json)
#   split      layers/split_zip.py: layers/upload_parts/aero_f1_layers.zip.001... each < 500 MB, SHA256SUMS,
#              JOIN.txt, and a real rejoin (cat) compared byte for byte with the zip
#   final      nothing under video_ref or the posted runs is newer than the start of this run; summary
#
# --dry-run    print every command, run only the read-only checks (preflight, text, fresh, clip list); it writes
#              only its own log and summary in layers/logs
# --skip       for tests: skip steps. Steps that need a skipped step's output then report instead of failing.
# --restack    rebuild render/<NAME> when its frames3d is older than the 3D layers (see "fresh")
# --render     build from render/<NAME> (default final_text); layers.json reference_frames follows it
# Log: layers/logs/build_deliverables_<UTC>.log; summary: layers/logs/build_deliverables_last.json
# (BUILD_LOG_DIR=<folder> puts them elsewhere). OTIO_PY=<python> overrides the OTIO venv.
set -uo pipefail

P="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RENDER=final_text
DRY=0
SKIP=","
RESTACK=0
PART_MIB=450
RGBA=1
WORKERS=3
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --render) RENDER="$2"; shift ;;
    --skip) SKIP=",$2,"; shift ;;
    --restack) RESTACK=1 ;;
    --part-mib) PART_MIB="$2"; shift ;;
    --no-rgba-check) RGBA=0 ;;
    --workers) WORKERS="$2"; shift ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

PY=python3
OTIO_PY="${OTIO_PY:-$P/../_pkg_work/otio_venv/bin/python}"
R="$P/render/$RENDER"
L="$P/layers"
UTC="$(date -u +%Y%m%dT%H%M%SZ)"
LOGDIR="${BUILD_LOG_DIR:-$L/logs}"      # BUILD_LOG_DIR: put this run's log, stamp and summary elsewhere
mkdir -p "$LOGDIR"
LOG="$LOGDIR/build_deliverables_$UTC.log"
[ $DRY = 1 ] && LOG="$LOGDIR/build_deliverables_dryrun_$UTC.log"
exec > >(tee "$LOG") 2>&1
STAMP="$LOGDIR/.build_deliverables_start_$UTC"
touch "$STAMP"
declare -A STATUS
ORDER=()
SOFT=0                   # 1 once a step whose output later steps need was skipped
WOULD_STOP=""            # dry run: the gate a real run would stop at
FAILED=0

say() { printf '\n=== %s\n' "$*"; }
skipped() { case "$SKIP" in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
mark() { [ -n "${STATUS[$1]:-}" ] && return 0; STATUS[$1]="$2"; ORDER+=("$1"); echo "--> $1: $2"; }   # first mark of a step wins
# cmd DIR ARGS...: print it, run it (not in --dry-run)
cmd() {
  local d="$1"; shift
  echo "\$ (cd ${d#$P/} && $*)"
  [ $DRY = 1 ] && return 0
  (cd "$d" && "$@")
}
# fail STEP MSG: stop, or report only when an earlier step it depends on was skipped (tests)
fail() {
  if [ $SOFT = 1 ]; then mark "$1" "FAILED (expected: an earlier step was skipped) - $2"; return 0; fi
  if [ $DRY = 1 ]; then mark "$1" "FAILED - $2"; FAILED=1; return 0; fi     # a dry run reports every problem
  mark "$1" "FAILED - $2"; FAILED=1; summary; exit 1
}
summary() {
  rm -f "$STAMP"
  {
    printf '{"utc": "%s", "dry_run": %s, "render": "%s", "skip": "%s", "log": "%s", "steps": [' \
      "$UTC" "$([ $DRY = 1 ] && echo true || echo false)" "$RENDER" "$(s="${SKIP#,}"; echo "${s%,}")" "$LOG"
    local first=1
    for s in "${ORDER[@]}"; do
      [ $first = 1 ] || printf ', '
      first=0
      printf '{"step": "%s", "status": %s}' "$s" "$($PY -c 'import json,sys; print(json.dumps(sys.argv[1]))' "${STATUS[$s]}")"
    done
    printf '], "failed": %s}\n' "$([ $FAILED = 1 ] && echo true || echo false)"
  } > "$LOGDIR/build_deliverables_last$([ $DRY = 1 ] && echo _dryrun).json"
  echo
  echo "summary: $LOGDIR/build_deliverables_last$([ $DRY = 1 ] && echo _dryrun).json"
}

# ---------------------------------------------------------------- preflight
say "preflight (render/$RENDER, $( [ $DRY = 1 ] && echo dry run || echo build ))"
problems=()
for t in python3 ffmpeg ffprobe cat; do command -v $t >/dev/null || problems+=("missing tool: $t"); done
$PY -c "import numpy, PIL, scipy" 2>/dev/null || problems+=("python3 needs numpy, Pillow and scipy")
if ! skipped timelines; then
  [ -x "$OTIO_PY" ] && "$OTIO_PY" -c "import opentimelineio" 2>/dev/null \
    || problems+=("no OTIO python at $OTIO_PY (set OTIO_PY=<python with opentimelineio, otio-fcp-adapter, otio-fcpx-xml-adapter>)")
fi
for f in "$L/layers.json" "$P/numbers/text.json" "$P/edit/copy.json" "$P/render/encode.sh" "$P/render/stack_smoke_3d.py" \
         "$R/meta" "$R/masks" "$R/scene_info.json" "$P/render/text_inputs" "$L/text_cards" "$L/logs/pass_smoke.json"; do
  [ -e "$f" ] || problems+=("missing input: ${f#$P/}")
done
for d in frames frames3d; do
  n=$(ls "$R/$d" 2>/dev/null | grep -c '^[0-9]\{4\}\.png$')
  [ "$n" = 690 ] || problems+=("render/$RENDER/$d has $n frames, not 690")
done
# output folders and files: never a symlink, never inside video_ref or the posted runs (render/out_guard.py)
guard=$($PY - "$P" "$RENDER" <<'EOF'
import os, sys
P, RENDER = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(P, "render"))
from out_guard import check_out_dir
bad = []
def chk(p, what, **kw):
    try:
        check_out_dir(p, what, **kw)
    except SystemExit as e:
        bad.append(str(e))
R = os.path.join(P, "render", RENDER)
chk(R, "render folder", links_inside_ok=True)
for d in ("frames", "frames3d"):
    chk(os.path.join(R, d), d)
L = os.path.join(P, "layers")
chk(L, "layers folder", links_inside_ok=True)
for d in ("mov", "timeline", "logs", "upload_parts"):
    chk(os.path.join(L, d), d)
for f in ("aero_f1_4x5.mp4", "aero_f1_4x5_no_text.mp4", "aero_f1_layers.zip", "layers.json", "README_EDITING.md",
          "stack_check.json", "stack_check_mov_rgba64.json", "stack_check_mov_rgba.json"):
    p = os.path.join(L, f)
    if os.path.islink(p):
        bad.append(f"layers/{f} is a symlink ({os.readlink(p)}): remove it; outputs are written as new files")
print("\n".join(bad))
EOF
)
[ -n "$guard" ] && while IFS= read -r g; do problems+=("$g"); done <<< "$guard"
CUT=$($PY -c "import json; print(json.load(open('$L/layers.json')).get('cut'))" 2>/dev/null)
echo "cut: $CUT; render: render/$RENDER; video_ref: $P/../video_ref"
[ "$CUT" = smoke ] || problems+=("layers.json cut is '$CUT': this script builds the smoke cut (frames3d = the stack of the layers)")
export AERO_RENDER="$RENDER"          # build_layers_json.py: reference_frames = render/$RENDER/frames
if [ -f "$P/video_ref_assets.sha256" ]; then
  if (cd "$P/assets" && sha256sum -c --quiet "$P/video_ref_assets.sha256" >/dev/null 2>&1); then
    echo "assets/ unchanged since video_ref_assets.sha256 (video_ref/assets is a symlink to it)"
  else
    echo "WARNING: assets/ differs from video_ref_assets.sha256: video_ref/assets (a symlink into assets/) no longer shows the frozen state"
  fi
fi
if [ ${#problems[@]} -gt 0 ]; then
  printf '  %s\n' "${problems[@]}"
  fail preflight "${#problems[@]} problem(s)"
else
  mark preflight ok
fi

# ---------------------------------------------------------------- text (read only)
say "text layers current with edit/copy.json"
if skipped text; then mark text skipped; else
  echo "\$ python3 edit/apply_wording.py --check"
  if (cd "$P" && $PY edit/apply_wording.py --check | tail -4); then mark text ok
  else fail text "copy.json or numbers/ changed after the text layers were rendered: run python3 edit/apply_wording.py, recompose render/$RENDER, look at new stills, then run this again"; fi
fi

# ---------------------------------------------------------------- layers.json
say "layers.json"
if skipped layers; then mark layers skipped; else
  cmd "$L" $PY build_layers_json.py | tail -2 || fail layers "build_layers_json.py failed"
  mark layers "$([ $DRY = 1 ] && echo 'dry run' || echo ok)"
fi

# ---------------------------------------------------------------- fresh (read only unless --restack)
say "render/$RENDER/frames3d = the stack of the in-stack 3D layers"
fresh=$($PY - "$P" "$R" <<'EOF'
import json, os, sys
from pathlib import Path
P, R = Path(sys.argv[1]), Path(sys.argv[2])
man = json.loads((P / "layers" / "layers.json").read_text())
order = [L["name"] for L in sorted((L for L in man["layers"] if L["in_stack"] and L["kind"] == "3d"), key=lambda L: L["order"])]
rec = R / "frames3d_stack.json"
why = []
if not rec.exists():
    why.append(f"no {rec.name} (frames3d was not made by stack_smoke_3d.py)")
else:
    j = json.loads(rec.read_text())
    if j.get("order") != order:
        why.append(f"stacked with {j.get('order')}, the stack now is {order}")
    t = rec.stat().st_mtime
    newer = {}
    for n in order:
        for q in (P / "layers" / "png" / n).glob("[0-9][0-9][0-9][0-9].png"):
            if q.stat().st_mtime > t:
                newer[n] = newer.get(n, 0) + 1
    if newer:
        why.append("PNGs newer than frames3d: " + ", ".join(f"{n} {k}" for n, k in newer.items()))
print("ok" if not why else "STALE: " + "; ".join(why))
EOF
)
echo "$fresh"
if [ "$fresh" = ok ]; then mark fresh ok
elif [ $RESTACK = 1 ]; then
  echo "--restack: rebuilding render/$RENDER (the picture changes: make and look at new stills before you send anything)"
  cmd "$P/render" $PY stack_smoke_3d.py "$RENDER" all --workers "$WORKERS" | tail -2 || fail fresh "stack_smoke_3d.py failed"
  cmd "$P/render" $PY compose.py "$RENDER" all | tail -1 || fail fresh "compose.py failed"
  cmd "$P/render" $PY compose.py "$RENDER" all --layout-only | tail -1 || fail fresh "compose.py --layout-only failed"
  mark fresh "restacked and recomposed ($fresh)"
elif [ $DRY = 1 ]; then mark fresh "$fresh (a real run stops here; --restack rebuilds it)"; WOULD_STOP="fresh ($fresh)"
else fail fresh "$fresh. The 3D layers changed after render/$RENDER was stacked, so it no longer shows them. Re-run with --restack (then look at new stills: the picture changed), or put the layers back"; fi

# ---------------------------------------------------------------- layout (read only)
say "layout check on all frames"
if skipped layout; then mark layout skipped; else
  cmd "$P/render" $PY check_layout.py "$RENDER" | tail -4 || fail layout "check_layout.py $RENDER failed"
  mark layout "$([ $DRY = 1 ] && echo 'dry run' || echo PASS)"
fi

# ---------------------------------------------------------------- stack_png
say "PNG layers stacked vs render/$RENDER/frames"
if skipped stack_png; then mark stack_png skipped; SOFT=1; else
  cmd "$L" $PY stack.py --ref "../render/$RENDER/frames" --workers "$WORKERS" | tail -5 || fail stack_png "stack.py: the layers do not stack to render/$RENDER/frames. After a wording edit recompose first: (cd render && python3 compose.py $RENDER all && python3 compose.py $RENDER all --layout-only), look at new stills, run again"
  if [ $DRY = 0 ]; then
    $PY -c "
import json, sys
s = json.load(open('$L/stack_check.json'))['summary']
v = s.get('vs_frames3d') or {}
print(f\"round8: {s['round8']['frames_identical']} of {s['round8']['frames']} frames identical; 3D only vs frames3d: {v.get('frames_identical')} identical, {len(v.get('frames_failing', []))} failing\")
sys.exit(0 if s['passes_target_all_frames'] and v and not v['frames_failing'] else 1)" || fail stack_png "stack_check.json: not every frame passes (see the recompose hint above)"
  fi
  mark stack_png "$([ $DRY = 1 ] && echo 'dry run' || echo PASS)"
fi

# ---------------------------------------------------------------- encode
mp4check() {   # mp4check MP4 FRAMES_DIR
  $PY - "$1" "$2" <<'EOF'
import json, re, subprocess, sys
mp4, frames = sys.argv[1], sys.argv[2]
j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                               "stream=codec_name,width,height,r_frame_rate,nb_read_frames,pix_fmt,color_range,color_space,"
                               "color_transfer,color_primaries", "-of", "json", mp4],
                              check=True, capture_output=True, text=True).stdout)["streams"][0]
ok = (j["codec_name"] == "h264" and j["width"] == 1080 and j["height"] == 1350 and j["r_frame_rate"] == "30/1"
      and int(j["nb_read_frames"]) == 690 and j["pix_fmt"] == "yuv420p")
# fix5 (PV4-4): the stream must say how to turn it back into RGB (BT.709, limited range: encode.sh), and the PSNR is
# taken in RGB after decoding it the way its tags say, so an encode whose matrix differs from its tags fails here.
# (Before: both sides were converted to yuv420p with the same default matrix, which cannot see a matrix mismatch.)
tags = {k: j.get(k, "unknown") for k in ("color_space", "color_primaries", "color_transfer", "color_range")}
tags_ok = tags == {"color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709", "color_range": "tv"}
ok = ok and tags_ok
r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", mp4, "-framerate", "30", "-start_number", "0", "-i",
                    f"{frames}/%04d.png", "-lavfi",
                    f"[0:v]scale=in_color_matrix={tags['color_space'] if tags_ok else 'bt601'}:in_range="
                    f"{tags['color_range'] if tags_ok else 'tv'},format=rgb24[a];[1:v]format=rgb24[b];[a][b]psnr",
                    "-f", "null", "-"], capture_output=True, text=True).stderr
m = re.search(r"average:([0-9.inf]+) min:([0-9.inf]+)", r)
avg, mn = (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)
ok = ok and avg >= 38 and mn >= 33         # RGB PSNR; the BT.601 encode of fix4 measured 45.4 average (verifier)
print(f"{mp4}: {j['codec_name']} {j['width']}x{j['height']} {j['r_frame_rate']} {j['nb_read_frames']} frames; "
      f"colour tags {'/'.join(tags.values())} ({'ok' if tags_ok else 'NOT bt709/bt709/bt709/tv'}); "
      f"RGB PSNR vs {frames} (decoded as tagged): average {avg:.1f} dB, min {mn:.1f} dB -> {'ok' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
}
say "MP4s from render/$RENDER"
if skipped encode; then mark encode skipped; else
  T="$R/_build_tmp"
  echo "\$ (cd render && ./encode.sh $RENDER $RENDER/_build_tmp/aero_f1_4x5.mp4) && mv it to layers/aero_f1_4x5.mp4 (and render/$RENDER/aero_f1_4x5.mp4)"
  echo "\$ ln -sfn ../frames3d render/$RENDER/_no_text/frames && (cd render && ./encode.sh $RENDER/_no_text $RENDER/_build_tmp/aero_f1_4x5_no_text.mp4) && mv it to layers/"
  if [ $DRY = 0 ]; then
    for d in "$T" "$R/_no_text"; do [ -L "$d" ] && fail encode "$d is a symlink: remove it"; done
    rm -rf "$T" && mkdir -p "$T" "$R/_no_text"
    (cd "$P/render" && ./encode.sh "$RENDER" "$RENDER/_build_tmp/aero_f1_4x5.mp4") || fail encode "encode.sh (with text) failed"
    mp4check "$T/aero_f1_4x5.mp4" "$R/frames" || fail encode "aero_f1_4x5.mp4 check"
    [ -L "$R/_no_text/frames" ] || [ ! -e "$R/_no_text/frames" ] || fail encode "render/$RENDER/_no_text/frames exists and is not a link"
    ln -sfn ../frames3d "$R/_no_text/frames"
    (cd "$P/render" && ./encode.sh "$RENDER/_no_text" "$RENDER/_build_tmp/aero_f1_4x5_no_text.mp4") || fail encode "encode.sh (no text) failed"
    mp4check "$T/aero_f1_4x5_no_text.mp4" "$R/frames3d" || fail encode "aero_f1_4x5_no_text.mp4 check"
    cp "$T/aero_f1_4x5.mp4" "$L/.aero_f1_4x5.mp4.tmp" && mv -f "$L/.aero_f1_4x5.mp4.tmp" "$L/aero_f1_4x5.mp4"
    cp "$T/aero_f1_4x5_no_text.mp4" "$L/.aero_f1_4x5_no_text.mp4.tmp" && mv -f "$L/.aero_f1_4x5_no_text.mp4.tmp" "$L/aero_f1_4x5_no_text.mp4"
    mv -f "$T/aero_f1_4x5.mp4" "$R/aero_f1_4x5.mp4" && rm -rf "$T"
    rm -f "$R/_no_text/frames" && rmdir "$R/_no_text"
  fi
  mark encode "$([ $DRY = 1 ] && echo 'dry run' || echo ok)"
fi

# ---------------------------------------------------------------- movs
say "editor clips"
TODO=$(cd "$L" && $PY clip_status.py --list)
(cd "$L" && $PY clip_status.py | tail -1)
if skipped movs; then mark movs "skipped (to rebuild: ${TODO:-none})"; [ -n "$TODO" ] && SOFT=1
else
  if [ -n "$TODO" ]; then
    cmd "$L" $PY make_movs.py --only "$TODO" || fail movs "make_movs.py failed"
  else echo "all clips current"; fi
  if [ $DRY = 0 ]; then (cd "$L" && $PY clip_status.py --check | tail -1) || fail movs "clips still out of date"; fi
  mark movs "$([ $DRY = 1 ] && echo "dry run (would rebuild: ${TODO:-none})" || echo "ok (rebuilt: ${TODO:-none})")"
fi
cmd "$L" $PY build_layers_json.py | tail -1 || fail movs "build_layers_json.py failed"

# ---------------------------------------------------------------- timelines
say "timelines"
if skipped timelines; then mark timelines skipped; SOFT=1; else
  cmd "$L" "$OTIO_PY" make_timeline.py || fail timelines "make_timeline.py: a timeline check failed"
  mark timelines "$([ $DRY = 1 ] && echo 'dry run' || echo ok)"
fi

# ---------------------------------------------------------------- stack_mov
say "clips stacked vs render/$RENDER/frames"
if skipped stack_mov; then mark stack_mov skipped; SOFT=1
elif [ $SOFT = 1 ] && [ -n "$TODO" ]; then mark stack_mov "not run: the clips were not rebuilt (movs skipped)"
else
  cmd "$L" $PY stack.py --source mov --mov-decode rgba64 --ref "../render/$RENDER/frames" --workers "$WORKERS" | tail -4 \
    || fail stack_mov "the clips (rgba64 decode) do not stack to render/$RENDER/frames"
  if [ $RGBA = 1 ]; then
    cmd "$L" $PY stack.py --source mov --mov-decode rgba --ref "../render/$RENDER/frames" --workers "$WORKERS" | tail -4 \
      || fail stack_mov "the clips (rgba decode) do not stack to render/$RENDER/frames"
  fi
  mark stack_mov "$([ $DRY = 1 ] && echo 'dry run' || echo PASS)"
fi

# ---------------------------------------------------------------- abs_test
say "make_absolute.py on the download layout"
if skipped abs_test; then mark abs_test skipped; else
  cmd "$L" $PY test_make_absolute.py || fail abs_test "make_absolute.py test failed"
  mark abs_test "$([ $DRY = 1 ] && echo 'dry run' || echo PASS)"
fi

# ---------------------------------------------------------------- readme
say "layers.json (with the new checks) and README_EDITING.md"
if skipped readme; then mark readme skipped; else
  cmd "$L" $PY build_layers_json.py | tail -1 || fail readme "build_layers_json.py failed"
  cmd "$L" $PY build_readme_editing.py || fail readme "build_readme_editing.py failed"
  if [ $DRY = 0 ]; then
    $PY - "$L" <<'EOF' || fail readme "layers.json / README_EDITING.md still list something out of date"
import json, sys
from pathlib import Path
L = Path(sys.argv[1])
m = json.loads((L / "layers.json").read_text())
ps = m["package_status"]
bad = [f"{k}: {v}" for k, v in ps.items() if k not in ("how_to_rebuild", "clips_to_rebuild") and v != "current"]
if ps.get("clips_to_rebuild"):
    bad.append("clips to rebuild: " + ",".join(ps["clips_to_rebuild"]))
md = (L / "README_EDITING.md").read_text()
if "Not rebuilt yet" in md:
    bad.append("README_EDITING.md says 'Not rebuilt yet'")
sc = m.get("stack_check", {}).get("summary", {}).get("round8", {})
if sc and f"{sc.get('frames_identical')} of {sc.get('frames')} frames identical" not in md and "Worst frame" not in md:
    bad.append("README_EDITING.md does not quote layers.json's stack check")
print("layers.json package_status all current; README matches" if not bad else "\n".join(bad))
sys.exit(1 if bad else 0)
EOF
  fi
  mark readme "$([ $DRY = 1 ] && echo 'dry run' || echo ok)"
fi

# ---------------------------------------------------------------- zip
say "zip"
if skipped zip; then mark zip skipped; else
  cmd "$L" $PY make_zip.py || fail zip "make_zip.py failed"
  cmd "$L" $PY verify_zip.py || fail zip "verify_zip.py: the zip does not match layers.json and the files"
  mark zip "$([ $DRY = 1 ] && echo 'dry run' || echo PASS)"
fi

# ---------------------------------------------------------------- split
say "upload parts (< 500 MB each)"
if skipped split; then mark split skipped; else
  cmd "$L" $PY split_zip.py --part-mib "$PART_MIB" || fail split "split_zip.py: the parts do not rejoin into the zip"
  mark split "$([ $DRY = 1 ] && echo 'dry run' || echo PASS)"
fi

# ---------------------------------------------------------------- final
say "frozen folders untouched; summary"
newer=""
FROZEN=$(cd "$P/render" && AERO_FROZEN= $PY -c "from out_guard import frozen_dirs; print('\n'.join(frozen_dirs()))")
while IFS= read -r d; do
  [ -d "$d" ] && newer+=$(find "$d" -newer "$STAMP" -print 2>/dev/null | head -5)
done <<< "$FROZEN"
if [ -n "$newer" ]; then echo "$newer"; fail final "files under video_ref or the posted runs changed during this run"; fi
echo "nothing under these is newer than the start of this run:"; sed 's/^/  /' <<< "$FROZEN"
if [ $DRY = 0 ]; then
  for f in "$L/aero_f1_4x5.mp4" "$L/aero_f1_4x5_no_text.mp4" "$L/aero_f1_layers.zip"; do
    [ -f "$f" ] && printf '%s  %s bytes  %s\n' "${f#$P/}" "$(stat -c %s "$f")" "$(sha256sum "$f" | cut -c1-16)..."
  done
  [ -d "$L/upload_parts" ] && ls -l "$L/upload_parts"
fi
mark final ok
summary
_sk="${SKIP#,}"; _sk="${_sk%,}"
[ $SOFT = 1 ] && echo "NOTE: steps were skipped (--skip $_sk); this was not a complete build."
if [ $FAILED = 1 ]; then echo "DRY RUN: problems above (FAILED lines); a real run would stop at the first."; exit 1; fi
if [ $DRY = 1 ] && [ -n "$WOULD_STOP" ]; then
  echo "DRY RUN: every input is there, but a real run would stop at $WOULD_STOP. Nothing was built."; exit 1
fi
[ $DRY = 1 ] && echo "DRY RUN: every input is there; nothing was built."
exit 0
