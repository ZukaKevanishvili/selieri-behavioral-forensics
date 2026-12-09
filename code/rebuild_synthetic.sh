#!/usr/bin/env bash
# rebuild_synthetic.sh — regenerate ONLY the synthetic arms.
#
# Deliberately does not run build_corpus.sh: the real_* shards have already had
# their banned-player games removed by split_banned.py, so they now sit below
# N_INJECT and the build's resume guard would helpfully add those games straight
# back in.
#
# Rebuilt here because the synthetic length distribution changed twice:
#   * games reaching the ply cap are now DISCARDED rather than truncated
#     (a 19-25% spike at exactly 110 plies against 0.8% for real games)
#   * the resignation threshold is drawn per game rather than fixed, which
#     widens the distribution the way real players' differing tolerances do
set -u
OUT=../study_data
N=${N:-200}
LEVELS="1100 1300 1500 1700 1900"

echo "############ synthetic self-play ############"
for lv in $LEVELS; do
  f="$OUT/gen_${lv}.pgn"
  if [ -s "$OUT/gen_${lv}_meta.jsonl" ]; then
    have=$(wc -l < "$OUT/gen_${lv}_meta.jsonl" | tr -d ' ')
    [ "$have" -ge "$N" ] && { echo "  skip gen_$lv ($have)"; continue; }
  fi
  echo "--- gen maia-$lv"
  python generate_games.py --level "$lv" --n "$N" --out "$f" --seed "$lv" \
      || echo "  FAILED gen_$lv"
done

echo
echo "############ injection over self-play ############"
for lv in $LEVELS; do
  lbl="$OUT/gen_${lv}_inj_labels.jsonl"
  if [ -s "$lbl" ]; then
    have=$(wc -l < "$lbl" | tr -d ' ')
    [ "$have" -ge "$N" ] && { echo "  skip gen_${lv}_inj ($have)"; continue; }
    echo "  resume gen_${lv}_inj ($have/$N)"
  fi
  echo "--- inject gen_$lv"
  python inject_cheat.py --pgn "$OUT/gen_${lv}.pgn" --out-dir "$OUT" \
      --prefix "gen_${lv}_inj" --cheat-frac 0.5 --rate 0.20 --threads 4 \
      --limit "$N" || echo "  FAILED inject gen_$lv"
done

echo
echo "############ hybrid played-out cheater games ############"
for lv in $LEVELS; do
  lbl="$OUT/hybrid_${lv}_labels.jsonl"
  if [ -s "$lbl" ]; then
    have=$(wc -l < "$lbl" | tr -d ' ')
    [ "$have" -ge "$N" ] && { echo "  skip hybrid_$lv ($have)"; continue; }
    echo "  resume hybrid_$lv ($have/$N)"
  fi
  echo "--- hybrid maia-$lv"
  python simulate_hybrid.py --white-level "$lv" --n "$N" --cheat-frac 0.5 \
      --seed "$((lv + 7))" --out "$OUT/hybrid_${lv}.pgn" \
      || echo "  FAILED hybrid_$lv"
done

echo
echo "############ DONE ############"
wc -l "$OUT"/gen_*_inj_labels.jsonl "$OUT"/hybrid_*_labels.jsonl 2>/dev/null | tail -15
