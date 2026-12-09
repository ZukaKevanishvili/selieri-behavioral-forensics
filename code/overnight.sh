#!/usr/bin/env bash
# overnight.sh — run the remaining pipeline unattended.
#
# Launched detached (PowerShell Start-Process) so it survives the agent session
# closing; background jobs started from the tool shell do not.
#
# Order matters in one place: split_banned.py must run before any real shard is
# extracted, because it removes the games of later-banned accounts and the
# analysis reads labels out of the features file. extract_ready.sh enforces this
# by refusing to touch a real_* shard until its .final marker exists.
#
# Every stage is resumable, so killing and relaunching this script is safe.
cd /c/Users/Zura/Desktop/Selieri/study || exit 9
export PYTHONIOENCODING=utf-8
OUT=../study_data

echo "=== overnight run started $(date) ==="

# --- stage A: finish injection on both arms, in parallel ------------------
# Two extraction workers run alongside; they will only pick up synthetic and
# hybrid shards for now, since real shards are gated on the split.
echo "--- stage A: injection (+2 extraction workers)"
bash rebuild_synthetic.sh > "$OUT/ov_rebuild.log" 2>&1 &
A1=$!
bash reinject_real.sh     > "$OUT/ov_reinject.log" 2>&1 &
A2=$!
WORKER=a SF_THREADS=2 bash extract_ready.sh > "$OUT/ov_extract_a.log" 2>&1 &
E1=$!
WORKER=b SF_THREADS=2 bash extract_ready.sh > "$OUT/ov_extract_b.log" 2>&1 &
E2=$!

wait $A1 $A2
echo "--- injection complete $(date)"

# --- stage B: finalise the real shards ------------------------------------
# reinject_real.sh already calls split_banned.py, but run it again: it is
# idempotent and this guarantees the .final markers exist before the extra
# workers start looking for real shards.
echo "--- stage B: banned-player split"
python split_banned.py > "$OUT/ov_split.log" 2>&1
echo "--- split complete $(date)"

# --- stage C: scale extraction up now the cores are free ------------------
echo "--- stage C: +2 extraction workers"
WORKER=c SF_THREADS=2 bash extract_ready.sh > "$OUT/ov_extract_c.log" 2>&1 &
E3=$!
WORKER=d SF_THREADS=2 bash extract_ready.sh > "$OUT/ov_extract_d.log" 2>&1 &
E4=$!

wait $E1 $E2 $E3 $E4
echo "=== extraction complete $(date) ==="

# --- stage D: first pass at the three questions ---------------------------
echo "--- stage D: analysis"
python train_eval.py --experiment all --epochs 25 > "$OUT/ov_results.log" 2>&1
echo "=== overnight run finished $(date) ==="
