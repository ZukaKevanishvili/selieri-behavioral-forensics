#!/usr/bin/env bash
# extract_v2.sh — v2 feature extraction (schema v2-sf-maia1-maia2-maia3).
#
# Writes to ${base}_v2_features.jsonl, leaving the v1 files untouched: v1 has
# no Maia-3 channel, so mixing the two would silently produce rows with
# different column sets. Locks, fail-counters and skip markers are likewise
# v2-scoped so a stale v1 lock cannot block a v2 worker.
#
#   WORKER=a bash extract_v2.sh      # run several with different WORKER ids
set -u
OUT=../study_data
SF_THREADS=${SF_THREADS:-2}
POLL=${POLL:-120}
WORKER=${WORKER:-0}

# Maia-3 is a torch model. Left to itself torch grabs every core and fights
# Stockfish and the nine lc0 processes for them, which cost ~120 s/game.
export SELIERI_TORCH_THREADS=${SELIERI_TORCH_THREADS:-1}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONIOENCODING=utf-8

SHARDS="gen_1100_inj gen_1300_inj gen_1500_inj gen_1700_inj gen_1900_inj
        gen2_1100_1300_inj gen2_1400_1600_inj gen2_1700_1900_inj
        real_1100_1300_inj real_1400_1600_inj real_1700_1900_inj
        real_2000_2200_inj real_2300_2500_inj real_2300_2500b_inj
        real_2500_3000_inj
        hybrid_1100 hybrid_1300 hybrid_1500 hybrid_1700 hybrid_1900
        validation_banned"

feat_for() { echo "$OUT/${1}_v2_features.jsonl"; }

pgn_for() {         # hybrid shards keep their PGN under a different name
  case "$1" in
    hybrid_*) echo "$OUT/${1}.pgn" ;;
    *)        echo "$OUT/${1}_games.pgn" ;;
  esac
}

done_already() {    # v2 features complete for this shard?
  local fe lbl
  fe=$(feat_for "$1"); lbl="$OUT/${1}_labels.jsonl"
  [ -s "$fe" ] || return 1
  [ "$(wc -l < "$fe" | tr -d ' ')" -ge "$(wc -l < "$lbl" | tr -d ' ')" ]
}

while true; do
  worked=0
  pending=0
  for b in $SHARDS; do
    done_already "$b" && continue
    [ -f "$OUT/${b}_v2.skip" ] && continue
    [ -s "$OUT/${b}_labels.jsonl" ] || continue
    pending=$((pending + 1))

    pgn=$(pgn_for "$b")
    [ -s "$pgn" ] || continue

    lock="$OUT/${b}_v2.lock"
    if ! ( set -o noclobber; echo "$WORKER $$" > "$lock" ) 2>/dev/null; then
      continue
    fi

    fe=$(feat_for "$b")
    echo "=== [$WORKER] $b  $(date +%H:%M:%S)"
    before=0
    [ -s "$fe" ] && before=$(wc -l < "$fe" | tr -d ' ')
    python extract_features.py --pgn "$pgn" \
        --labels "$OUT/${b}_labels.jsonl" --out "$fe" \
        --threads "$SF_THREADS" --resume || echo "  FAILED $b"
    after=0
    [ -s "$fe" ] && after=$(wc -l < "$fe" | tr -d ' ')
    rm -f "$lock"

    # Give up on a shard that makes no progress, rather than retrying it
    # forever: a missing metadata field once had a worker restart the same
    # shard 285 times across eight hours, burning a core and producing nothing.
    if [ "$after" -le "$before" ]; then
      fails="$OUT/${b}_v2.fails"
      n=1
      [ -f "$fails" ] && n=$(( $(cat "$fails") + 1 ))
      echo "$n" > "$fails"
      echo "  [$WORKER] $b made no progress (attempt $n)"
      [ "$n" -ge 3 ] && { echo "  [$WORKER] GIVING UP on $b"; echo giving-up > "$OUT/${b}_v2.skip"; }
      continue
    fi
    rm -f "$OUT/${b}_v2.fails"
    worked=1
  done

  [ "$pending" -eq 0 ] && { echo "=== [$WORKER] all shards extracted"; break; }
  if [ "$worked" -eq 0 ]; then
    echo "=== [$WORKER] nothing free ($pending pending), sleeping ${POLL}s"
    sleep "$POLL"
  fi
done
