#!/usr/bin/env bash
# finish_sensitivity.sh — extract any sensitivity shard that is still short.
#
# The RAM guard retires the newest extraction workers when memory runs low, and
# it happened to retire all three `strong` shards. Extraction is `--resume` per
# shard and each worker owns its own output file, so a retired shard simply
# picks up from the rows already written. This relaunches whatever is behind,
# a few at a time, until everything is complete.
set -u
OUT=../study_data
MAX=${MAX:-4}
POLL=${POLL:-120}

short () {   # is this shard incomplete?
  local pre="$1" have=0 want=0
  [ -s "${pre}_labels.jsonl" ] || return 1
  want=$(wc -l < "${pre}_labels.jsonl" | tr -d ' ')
  [ -s "${pre}_v2_features.jsonl" ] && \
    have=$(wc -l < "${pre}_v2_features.jsonl" | tr -d ' ')
  [ "$have" -lt "$want" ]
}

# pgrep cannot see Windows processes from Git Bash and returns 0, which made
# this loop launch workers without bound. Count them through psutil instead.
running () { python count_extractors.py; }

while true; do
  pending=0
  for name in strong moderate sparse; do
    for k in 0 1 2; do
      pre="$OUT/sens_${name}_p${k}"
      short "$pre" || continue
      pending=$((pending + 1))
      # already being worked on?
      if [ "$(python count_extractors.py "sens_${name}_p${k}_games.pgn")" -gt 0 ]; then
        continue
      fi
      n=$(running)
      [ "$n" -ge "$MAX" ] && continue
      echo "$(date +%H:%M:%S) launching sens_${name}_p${k} (running=$n)"
      SELIERI_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        nohup python extract_features.py --pgn "${pre}_games.pgn" \
          --labels "${pre}_labels.jsonl" \
          --out "${pre}_v2_features.jsonl" --threads 2 --resume \
          > "${pre}_extract.log" 2>&1 &
      sleep 5
    done
  done
  if [ "$pending" -eq 0 ]; then
    echo "$(date +%H:%M:%S) all sensitivity shards complete"
    break
  fi
  sleep "$POLL"
done

echo "=== merging"
for name in sparse moderate strong; do
  cat "$OUT"/sens_${name}_p*_v2_features.jsonl \
      > "$OUT/sens_${name}_v2_features.jsonl" 2>/dev/null
  n=$(wc -l < "$OUT/sens_${name}_v2_features.jsonl" | tr -d ' ')
  echo "  $name: $n games"
done
echo "=== sensitivity corpus complete"
