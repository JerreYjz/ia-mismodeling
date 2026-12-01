#!/bin/bash
# bias_pieces.py on every stitched-truth key, then spline_pieces.py on the split keys, 4 processes each.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
T=$(mktemp -d)
awk -v d="$T" '{print > (d "/p" NR%4)}' keys_s1_pieces.txt
for f in "$T"/p*; do bash run_bias_pieces.sh $(cat "$f") & done; wait
echo "BIAS_PIECES DONE"
awk -v d="$T" '{print > (d "/s" NR%4)}' keys_s1_split.txt
for f in "$T"/s*; do bash run_spline_pieces.sh $(cat "$f") & done; wait
rm -rf "$T"
echo "SPLINE_PIECES DONE"
