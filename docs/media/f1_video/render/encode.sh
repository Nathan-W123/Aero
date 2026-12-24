#!/usr/bin/env bash
# Encode the composited frames into the LinkedIn 4:5 MP4.
#   ./encode.sh <out dir> [output.mp4]
# Expects <out>/frames/0000.png .. 0689.png (compose.py). Not run on the full video until the
# stills are approved.  Same settings as the SparLab tower encode: libx264, preset slow,
# CRF 17, High profile, yuv420p, +faststart, 30 fps, no audio.
set -euo pipefail
OUT="${1:?usage: encode.sh <out dir> [output.mp4]}"
MP4="${2:-$OUT/aero_f1_4x5.mp4}"
N=$(ls "$OUT"/frames/*.png | wc -l)
if [ "$N" -ne 690 ]; then echo "expected 690 frames in $OUT/frames, found $N" >&2; exit 1; fi
ffmpeg -y -hide_banner -loglevel warning \
  -framerate 30 -start_number 0 -i "$OUT/frames/%04d.png" \
  -c:v libx264 -preset slow -crf 17 -profile:v high -pix_fmt yuv420p \
  -r 30 -movflags +faststart -an "$MP4"
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,nb_read_frames \
  -show_entries format=duration,size -of default=noprint_wrappers=1 "$MP4"
