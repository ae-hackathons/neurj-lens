#!/bin/bash
# Joins the six rendered clips into one video with a 3 s lead-in (its first frame held), then builds the teleprompter
# video of exactly the same length, and a stacked version with both in one file.
# Render clips first: <matinee python> <matinee>/engine/render.py <clip>   (writes renders/<clip>.mp4)
set -euo pipefail
cd "$(dirname "$0")"
LEAD=3
mkdir -p export
: > export/clips.txt
for c in 0[1-6]-*/; do echo "file '../renders/${c%/}.mp4'" >> export/clips.txt; done
ffmpeg -y -loglevel error -f concat -safe 0 -i export/clips.txt \
    -vf "tpad=start_duration=${LEAD}:start_mode=clone" -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -r 30 \
    export/neurj-clips.mp4
TOTAL=$(ffprobe -v error -show_entries format=duration -of csv=p=0 export/neurj-clips.mp4)
echo "clip video: ${TOTAL} s"
../workspace-bench/.venv/bin/python make_teleprompter.py --total "$TOTAL" --out export/neurj-teleprompter.mp4
ffmpeg -y -loglevel error -i export/neurj-clips.mp4 -i export/neurj-teleprompter.mp4 \
    -filter_complex "[0:v]scale=1920:1080[a];[1:v]scale=1920:1080[b];[a][b]vstack=inputs=2" \
    -c:v libx264 -preset veryfast -crf 22 -pix_fmt yuv420p export/neurj-stacked.mp4
for f in export/neurj-clips.mp4 export/neurj-teleprompter.mp4 export/neurj-stacked.mp4; do
    echo "$f: $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f") s"
done
