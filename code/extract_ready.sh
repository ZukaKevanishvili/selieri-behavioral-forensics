#!/usr/bin/env bash
# extract_ready.sh — extract features from any shard that is finished, and keep
# picking up new ones as the corpus build completes them.
#
# A shard counts as READY when either:
#   * a .final marker exists (split_banned.py finalised it — deliberately short), or
#   * its label count has reached the expected target.
# Anything still being written is left alone: extracting a shard mid-injection
# would pair features against labels that are still moving.
#
# Extraction is resumable per shard, so this can be killed and restarted freely.
#
#   WORKER=a bash extract_ready.sh      # run several with different WORKER ids
set -u
OUT=../study_data
SF_THREADS=${SF_THREADS:-2}
POLL=${POLL:-300}
WORKER=${WORKER:-0}

target_for() {
  case "$1" in
    real_2300_2500_inj) echo 185 ;;
    *) echo 200 ;;
  esac
}

ready() {           # $1 = base (e.g. gen_1100_inj / hybrid_1500)
  local b="$1" lbl n t
  lbl="$OUT/${b}_labels.jsonl"
  [ -s "$lbl" ] || return 1

  # A finalised shard is ready whatever its count.
  [ -f "$OUT/${b}.final" ] && return 0

  # REAL shards are ready ONLY once finalised. split_banned.py removes the
  # games of later-banned accounts, and extracting before that runs would bake
  # those games into the features file — where the analysis reads labels from,
  # so they would re-enter training through the back door.
  case "$b" in real_*) return 1;; esac

  n=$(wc -l < "$lbl" | tr -d ' ')
  t=$(target_for "$b")
  [ "$n" -ge "$t" ]
}

done_already() {    # features complete for this shard?
  local b="$1" fe lbl
  fe="$OUT/${b}_features.jsonl"; lbl="$OUT/${b}_labels.jsonl"
  [ -s "$fe" ] || return 1
  [ "$(wc -l < "$fe" | tr -d ' ')" -ge "$(wc -l < "$lbl" | tr -d ' ')" ]
}

pgn_for() {         # hybrid shards keep their PGN under a different name
  local b="$1"
  case "$b" in
    hybrid_*) echo "$OUT/${b}.pgn" ;;
    *)        echo "$OUT/${b}_games.pgn" ;;
  esac
}

while true; do
  worked=0
  pending=0
  for b in gen_1100_inj gen_1300_inj gen_1500_inj gen_1700_inj gen_1900_inj \
           real_1100_1300_inj real_1400_1600_inj real_1700_1900_inj \
           real_2000_2200_inj real_2300_2500_inj \
           real_2300_2500b_inj real_2500_3000_inj \
           hybrid_1100 hybrid_1300 hybrid_1500 hybrid_1700 hybrid_1900 \
           validation_banned; do
    done_already "$b" && continue
    [ -f "$OUT/${b}.skip" ] && continue      # gave up on this one; needs a fix
    pending=$((pending + 1))
    ready "$b" || continue

    pgn=$(pgn_for "$b")
    [ -s "$pgn" ] || continue

    # a lock keeps parallel workers off the same shard
    lock="$OUT/${b}.lock"
    if ! ( set -o noclobber; echo "$WORKER $$" > "$lock" ) 2>/dev/null; then
      continue
    fi

    echo "=== [$WORKER] extracting $b  $(date +%H:%M:%S)"
    before=0
    [ -s "$OUT/${b}_features.jsonl" ] && before=$(wc -l < "$OUT/${b}_features.jsonl" | tr -d ' ')
    python extract_features.py --pgn "$pgn" \
        --labels "$OUT/${b}_labels.jsonl" \
        --out "$OUT/${b}_features.jsonl" \
        --threads "$SF_THREADS" --resume || echo "  FAILED $b"
    after=0
    [ -s "$OUT/${b}_features.jsonl" ] && after=$(wc -l < "$OUT/${b}_features.jsonl" | tr -d ' ')
    rm -f "$lock"

    # Give up on a shard that makes no progress. Without this a shard that
    # fails instantly is retried forever: a missing metadata field had one
    # worker restart the validation shard 285 times across eight hours,
    # producing nothing and burning a core the whole time.
    if [ "$after" -le "$before" ]; then
      fails="$OUT/${b}.fails"
      n=1
      [ -f "$fails" ] && n=$(( $(cat "$fails") + 1 ))
      echo "$n" > "$fails"
      echo "  [$WORKER] $b made no progress (attempt $n)"
      if [ "$n" -ge 3 ]; then
        echo "  [$WORKER] GIVING UP on $b after $n attempts — needs a fix"
        echo "giving-up" > "$OUT/${b}.skip"
      fi
      continue
    fi
    rm -f "$OUT/${b}.fails"
    worked=1
  done

  if [ "$pending" -eq 0 ]; then
    echo "=== [$WORKER] all shards extracted"
    break
  fi
  if [ "$worked" -eq 0 ]; then
    echo "=== [$WORKER] nothing ready ($pending pending), sleeping ${POLL}s"
    sleep "$POLL"
  fi
done
