#!/usr/bin/env bash
# Widen the high-Elo sample: the 2200+ band carries the thesis but is the
# thinnest (258 examples). New shards from a different month so players and
# games cannot duplicate the existing real_2300_2500 shard, which is already
# finalised and must not be disturbed.
set -u
OUT=../study_data
python fetch_lichess.py --month 2017-06 --elo-min 2300 --elo-max 2500 \
    --n 300 --out "$OUT/real_2300_2500b.pgn" --max-scan 12000000 \
    || echo "FAILED 2300-2500b"
python fetch_lichess.py --month 2017-06 --elo-min 2500 --elo-max 3000 \
    --n 200 --out "$OUT/real_2500_3000.pgn" --max-scan 12000000 \
    || echo "FAILED 2500-3000"
for b in real_2300_2500b real_2500_3000; do
  [ -s "$OUT/$b.pgn" ] || continue
  python inject_cheat.py --pgn "$OUT/$b.pgn" --out-dir "$OUT" \
      --prefix "${b}_inj" --cheat-frac 0.5 --rate 0.20 --threads 2 --limit 300 \
      || echo "FAILED inject $b"
done
python check_banned.py --meta "$OUT/real_2300_2500b_meta.jsonl" "$OUT/real_2500_3000_meta.jsonl" \
    --out "$OUT/banned_players_highelo.json" || echo "FAILED banned check"
echo "=== high-elo widening done ==="
