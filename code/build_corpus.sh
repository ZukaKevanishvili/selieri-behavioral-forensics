#!/usr/bin/env bash
# build_corpus.sh — assemble the rating-stratified study corpus.
#
# Stage 1  real games per rating band      (Lichess open database, CC0)
# Stage 2  synthetic games per Maia level  (nodes=1, sampled policy)
# Stage 3  cheat injection over BOTH sources, identical methodology
# Stage 4  feature extraction              (run separately - it is the long pole)
#
# Bands are chosen to straddle the Maia ladder so real and synthetic cover the
# same strength range, and to extend above it (2300-2500) because the study's
# central claim is about strong players, where Maia's ceiling is the hard case.
set -u

N_REAL=${N_REAL:-200}
N_GEN=${N_GEN:-200}
# Cap per shard at injection time too, so bands fetched at a larger N before the
# target was lowered still contribute exactly N_INJECT games.
N_INJECT=${N_INJECT:-200}
MONTH=${MONTH:-2017-04}
OUT=../study_data
mkdir -p "$OUT"

REAL_BANDS="1100:1300 1400:1600 1700:1900 2000:2200 2300:2500"
GEN_LEVELS="1100 1300 1500 1700 1900"

echo "############ STAGE 1: real games ############"
for band in $REAL_BANDS; do
  lo=${band%%:*}; hi=${band##*:}
  f="$OUT/real_${lo}_${hi}.pgn"
  if [ -s "$f" ]; then echo "  skip $f (exists)"; continue; fi
  echo "--- real $lo-$hi"
  python fetch_lichess.py --month "$MONTH" --elo-min "$lo" --elo-max "$hi" \
      --n "$N_REAL" --out "$f" --max-scan 8000000 || echo "  FAILED $lo-$hi"
done

echo
echo "############ STAGE 2: synthetic games ############"
for lv in $GEN_LEVELS; do
  f="$OUT/gen_${lv}.pgn"
  if [ -s "$f" ]; then echo "  skip $f (exists)"; continue; fi
  echo "--- maia-$lv"
  python generate_games.py --level "$lv" --n "$N_GEN" --out "$f" --seed "$lv" \
      || echo "  FAILED maia-$lv"
done

echo
echo "############ STAGE 2b: hybrid played-out cheater games ############"
# These are NOT injected afterwards: the cheat move is genuinely played and the
# opponent reacts to it, so the labels come out of the simulation itself. This
# is the arm that makes the per-game models meaningful — the counterfactual
# arm holds trajectories identical between classes, so game-level effects of
# cheating are nulled there by construction.
for lv in $GEN_LEVELS; do
  f="$OUT/hybrid_${lv}.pgn"
  lbl="$OUT/hybrid_${lv}_labels.jsonl"
  if [ -s "$lbl" ]; then
    have=$(wc -l < "$lbl" | tr -d ' ')
    if [ "$have" -ge "$N_GEN" ]; then echo "  skip hybrid_$lv (complete: $have)"; continue; fi
    echo "  resume hybrid_$lv (partial: $have/$N_GEN)"
  fi
  echo "--- hybrid maia-$lv"
  python simulate_hybrid.py --white-level "$lv" --n "$N_GEN" --cheat-frac 0.5 \
      --seed "$((lv + 7))" --out "$f" || echo "  FAILED hybrid maia-$lv"
done

echo
echo "############ STAGE 3: cheat injection ############"
for f in "$OUT"/real_*.pgn "$OUT"/gen_*.pgn; do
  # Skip the injector's own outputs — they match the same glob as its inputs,
  # so without this a rerun would inject the already-injected files.
  # hybrid_* already carry labels from the simulation and must not be injected
  case "$f" in *_inj_games.pgn|*_meta.jsonl|*hybrid_*|*smoke*|*test*) continue;; esac
  [ -s "$f" ] || continue
  base=$(basename "$f" .pgn)
  # Only skip a shard that is genuinely COMPLETE. A non-empty check is not
  # enough: an interrupted run leaves a truncated label file (one crash left 79
  # of 200 rows), and skipping on existence alone would silently bake the short
  # shard into the corpus.
  lbl="$OUT/${base}_inj_labels.jsonl"
  # A shard split_banned.py has finalised is deliberately short. Topping it up
  # re-adds the banned games and, because resume used to skip by count, also
  # duplicated and mispaired rows.
  if [ -f "$OUT/${base}_inj.final" ]; then
    echo "  skip $base (finalised: $(wc -l < "$lbl" | tr -d ' ') games)"
    continue
  fi
  want=$(grep -c '^\[Event' "$f")
  [ "$want" -gt "$N_INJECT" ] && want=$N_INJECT
  if [ -s "$lbl" ]; then
    have=$(wc -l < "$lbl" | tr -d ' ')
    if [ "$have" -ge "$want" ]; then echo "  skip $base (complete: $have)"; continue; fi
    # inject_cheat.py resumes from its own label file, so a partial shard is
    # continued rather than thrown away — an earlier crash cost 100 games.
    echo "  resume $base (partial: $have/$want)"
  fi
  echo "--- inject $base"
  python inject_cheat.py --pgn "$f" --out-dir "$OUT" --prefix "${base}_inj" \
      --cheat-frac 0.5 --rate 0.20 --threads 4 --limit "$N_INJECT" \
      || echo "  FAILED $base"
done

echo
echo "############ DONE ############"
wc -l "$OUT"/*_inj_labels.jsonl 2>/dev/null | tail -20
echo
echo "Next: feature extraction (the long pole). Run per shard, in parallel:"
echo "  python extract_features.py --pgn $OUT/<base>_inj_games.pgn \\"
echo "      --labels $OUT/<base>_inj_labels.jsonl \\"
echo "      --out $OUT/<base>_features.jsonl --resume"
