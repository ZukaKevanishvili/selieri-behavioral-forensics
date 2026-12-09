#!/usr/bin/env bash
# run_v2.sh — launch the full v2 extraction at a chosen worker count.
#
#   bash run_v2.sh 6          # 6 parallel workers
#
# Each worker runs extract_v2.sh, which picks shards off the list under a lock,
# so workers never collide and any of them can be killed and restarted without
# losing work: extraction resumes per shard from the rows already written.
set -u
N=${1:-6}
OUT=../study_data
LOGDIR=$OUT/v2_logs
mkdir -p "$LOGDIR"

echo "launching $N v2 extraction workers"
for i in $(seq 1 "$N"); do
  WORKER="w$i" SF_THREADS=${SF_THREADS:-2} \
    nohup bash extract_v2.sh > "$LOGDIR/worker_$i.log" 2>&1 &
  echo "  worker $i -> pid $! ($LOGDIR/worker_$i.log)"
done

cat <<'NOTE'

  progress:  bash v2_status.sh
  stop:      pkill -f extract_v2.sh   (safe; resumes on relaunch)
NOTE
# Deliberately no `wait`: the launcher spawns the workers under nohup and
# exits. Blocking here would tie the whole run's lifetime to the shell that
# started it, so a closed terminal or a reaped background task would take the
# extraction down with it.
