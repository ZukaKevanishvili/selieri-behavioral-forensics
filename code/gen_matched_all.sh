#!/usr/bin/env bash
# Matched synthetic arm: real opening prefixes + empirical rating pairings.
# Preserves gen_* (unmatched baseline) untouched; writes gen2_*.
set -u
OUT=../study_data
for band in 1100_1300 1400_1600 1700_1900 2000_2200 2300_2500; do
  f="$OUT/gen2_${band}.pgn"
  if [ -s "$OUT/gen2_${band}_meta.jsonl" ]; then
    have=$(wc -l < "$OUT/gen2_${band}_meta.jsonl" | tr -d ' ')
    [ "$have" -ge 200 ] && { echo "  skip gen2_$band ($have)"; continue; }
    echo "  resume gen2_$band ($have/200)"
  fi
  echo "--- matched band $band"
  python generate_matched.py --band "$band" --n 200 --seed 42 --out "$f" \
      || echo "  FAILED $band"
done
echo
echo "############ injection over matched arm ############"
for band in 1100_1300 1400_1600 1700_1900 2000_2200 2300_2500; do
  b="gen2_${band}"
  [ -s "$OUT/$b.pgn" ] || continue
  if [ -s "$OUT/${b}_inj_labels.jsonl" ]; then
    have=$(wc -l < "$OUT/${b}_inj_labels.jsonl" | tr -d ' ')
    [ "$have" -ge 200 ] && { echo "  skip ${b}_inj ($have)"; continue; }
  fi
  python inject_cheat.py --pgn "$OUT/$b.pgn" --out-dir "$OUT" \
      --prefix "${b}_inj" --cheat-frac 0.5 --rate 0.20 --threads 3 --limit 200 \
      || echo "  FAILED inject $b"
done
echo "=== matched arm complete ==="
