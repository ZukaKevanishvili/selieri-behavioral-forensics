#!/usr/bin/env bash
# Re-inject the real shards from their intact source PGNs, then re-apply the
# banned-player split. Needed because a count-based resume trimmed a PGN that
# the label file still indexed by original position, breaking the id->position
# pairing. Resume is now keyed on Site URL and split shards carry a .final
# marker, so this cannot recur.
set -u
OUT=../study_data
for b in real_1100_1300 real_1400_1600 real_1700_1900 real_2000_2200 real_2300_2500; do
  lbl="$OUT/${b}_inj_labels.jsonl"
  if [ -s "$lbl" ]; then
    have=$(wc -l < "$lbl" | tr -d ' ')
    [ "$have" -ge 200 ] && { echo "  skip $b ($have)"; continue; }
    echo "  resume $b ($have)"
  fi
  echo "--- inject $b"
  python inject_cheat.py --pgn "$OUT/${b}.pgn" --out-dir "$OUT" \
      --prefix "${b}_inj" --cheat-frac 0.5 --rate 0.20 --threads 3 --limit 200 \
      || echo "  FAILED $b"
done
echo
echo "--- re-applying banned split"
python split_banned.py
