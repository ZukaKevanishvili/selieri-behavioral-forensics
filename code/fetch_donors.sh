#!/usr/bin/env bash
# Opening-prefix donor pool for the matched synthetic arm.
# Deliberately a DIFFERENT month (2017-08) from every evaluation shard
# (2017-04, 2017-06) so no donor game can appear in the real corpus.
set -u
OUT=../study_data/donors
mkdir -p "$OUT"
for band in 1100:1300 1400:1600 1700:1900 2000:2200 2300:2500; do
  lo=${band%%:*}; hi=${band##*:}
  f="$OUT/donor_${lo}_${hi}.pgn"
  [ -s "$f" ] && { echo "  skip $f"; continue; }
  python fetch_lichess.py --month 2017-08 --elo-min "$lo" --elo-max "$hi" \
      --n 150 --out "$f" --max-scan 12000000 || echo "  FAILED $lo-$hi"
done
echo "=== donor pools done ==="
wc -l "$OUT"/*_meta.jsonl 2>/dev/null | tail -8
