#!/usr/bin/env bash
# v2_status.sh — how far along is the v2 extraction, and how long is left.
set -u
OUT=../study_data
SHARDS="gen_1100_inj gen_1300_inj gen_1500_inj gen_1700_inj gen_1900_inj
        gen2_1100_1300_inj gen2_1400_1600_inj gen2_1700_1900_inj
        real_1100_1300_inj real_1400_1600_inj real_1700_1900_inj
        real_2000_2200_inj real_2300_2500_inj real_2300_2500b_inj
        real_2500_3000_inj
        hybrid_1100 hybrid_1300 hybrid_1500 hybrid_1700 hybrid_1900
        validation_banned"

done_tot=0; want_tot=0
printf '  %-24s %6s %6s  %s\n' shard done want state
printf '  %s\n' '--------------------------------------------------------'
for b in $SHARDS; do
  want=0; [ -s "$OUT/${b}_labels.jsonl" ] && want=$(wc -l < "$OUT/${b}_labels.jsonl" | tr -d ' ')
  got=0;  [ -s "$OUT/${b}_v2_features.jsonl" ] && got=$(wc -l < "$OUT/${b}_v2_features.jsonl" | tr -d ' ')
  state=''
  [ -f "$OUT/${b}_v2.lock" ] && state='RUNNING'
  [ -f "$OUT/${b}_v2.skip" ] && state='SKIPPED'
  [ "$got" -ge "$want" ] && [ "$want" -gt 0 ] && state='done'
  printf '  %-24s %6d %6d  %s\n' "$b" "$got" "$want" "$state"
  done_tot=$((done_tot + got)); want_tot=$((want_tot + want))
done
echo
echo "  $done_tot / $want_tot games  ($((done_tot * 100 / (want_tot > 0 ? want_tot : 1)))%)"
n=$(ls "$OUT"/*_v2.lock 2>/dev/null | wc -l | tr -d ' ')
echo "  $n worker(s) currently on a shard"
