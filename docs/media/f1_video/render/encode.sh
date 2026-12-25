#!/usr/bin/env bash
# Encode the composited frames into the LinkedIn 4:5 MP4.
#   ./encode.sh <out dir> [output.mp4]
# Expects <out>/frames/0000.png .. 0689.png (compose.py). Not run on the full video until the
# stills are approved.  Same settings as the SparLab tower encode: libx264, preset slow,
# CRF 17, High profile, yuv420p, +faststart, 30 fps, no audio.
# fix5 (PV4-4): RGB -> YUV with the BT.709 matrix, limited (tv) range, and the stream tagged BT.709 (matrix,
# primaries, transfer, range). Before, swscale's default BT.601 matrix was used and nothing was tagged, so players
# and transcoders that read untagged HD as BT.709 shifted saturated colours (the Cp blues) by up to ~11 levels.
# The .mov clips (make_movs.py) are already BT.709.
set -euo pipefail
OUT="${1:?usage: encode.sh <out dir> [output.mp4]}"
MP4="${2:-$OUT/aero_f1_4x5.mp4}"
N=$(ls "$OUT"/frames/*.png | wc -l)
if [ "$N" -ne 690 ]; then echo "expected 690 frames in $OUT/frames, found $N" >&2; exit 1; fi
ffmpeg -y -hide_banner -loglevel warning \
  -framerate 30 -start_number 0 -i "$OUT/frames/%04d.png" \
  -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" \
  -c:v libx264 -preset slow -crf 17 -profile:v high -pix_fmt yuv420p \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
  -r 30 -movflags +faststart -an "$MP4"
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,nb_read_frames,color_range,color_space,color_transfer,color_primaries \
  -show_entries format=duration,size -of default=noprint_wrappers=1 "$MP4"
