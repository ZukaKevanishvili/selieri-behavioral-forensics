#!/usr/bin/env bash
# injection_sensitivity.sh — is the move-level result an artefact of how
# cheating was simulated?
#
# The corpus simulates assistance with one fixed policy: 20% of a cheater's
# moves replaced, engine depth jittered 12-22, sampled from the top 3 within a
# 30 cp loss cap. A detector could be sensitive to that specific recipe rather
# than to assistance in general, so the same real games are re-injected under
# three regimes spanning plausible behaviour:
#
#   sparse    8% of moves, top-5, 50 cp cap, shallow (d8-14)
#             — occasional noisy help at a few moments
#   moderate  the corpus default: 20%, top-3, 30 cp, d12-22
#   strong    40% of moves, top-1, 10 cp cap, deep (d18-26)
#             — frequent, near-deterministic best-move assistance
#
# The regimes were fixed in advance from what plausible cheating looks like and
# are NOT tuned to the outcome; an injection policy chosen to produce
# significance would answer no question at all.
#
# One band only. 2000-2200 is where the motivating claim lives (strong players
# whose honest moves already agree with the engine) while staying inside the
# real corpus. Re-extracting the whole corpus three times would cost days and
# buy no extra inference.
#
# Injection runs the three regimes concurrently; extraction shards each regime
# across workers, because serial extraction of 360 games would take ~13 h.
set -u
OUT=../study_data
BAND=${BAND:-real_2000_2200}
N=${N:-120}
SHARDS=${SHARDS:-3}          # sub-shards per regime -> 3 regimes x 3 = 9 workers
SRC="$OUT/${BAND}.pgn"
[ -s "$SRC" ] || { echo "missing $SRC"; exit 1; }

echo "=== injection sensitivity on $BAND ($N games per regime)"

inject () {   # name rate topk maxloss dmin dmax
  local name=$1 rate=$2 topk=$3 loss=$4 dmin=$5 dmax=$6
  local pre="sens_${name}"
  if [ -s "$OUT/${pre}_labels.jsonl" ] && \
     [ "$(wc -l < "$OUT/${pre}_labels.jsonl" | tr -d ' ')" -ge "$N" ]; then
    echo "  skip $name (already injected)"; return
  fi
  python inject_cheat.py --pgn "$SRC" --out-dir "$OUT" --prefix "$pre" \
      --cheat-frac 0.5 --rate "$rate" --topk "$topk" --max-loss-cp "$loss" \
      --depth-min "$dmin" --depth-max "$dmax" --limit "$N" --threads 3 \
      --seed 42 > "$OUT/sens_${name}_inject.log" 2>&1 \
      || echo "  FAILED inject $name"
}

echo "--- injecting three regimes concurrently"
inject sparse   0.08 5 50  8 14 &
inject moderate 0.20 3 30 12 22 &
inject strong   0.40 1 10 18 26 &
wait
for n in sparse moderate strong; do
  c=0; [ -s "$OUT/sens_${n}_labels.jsonl" ] && \
    c=$(wc -l < "$OUT/sens_${n}_labels.jsonl" | tr -d ' ')
  echo "    $n: $c games injected"
done

echo
echo "=== sharding and extracting (${SHARDS} workers per regime)"
python - "$OUT" "$SHARDS" sparse moderate strong <<'PYEOF'
import json, os, sys
import chess.pgn
out, nsh, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
for name in names:
    pre = os.path.join(out, 'sens_' + name)
    lp, gp = pre + '_labels.jsonl', pre + '_games.pgn'
    if not (os.path.isfile(lp) and os.path.isfile(gp)):
        continue
    rows = [json.loads(l) for l in open(lp, encoding='utf-8')]
    games = []
    with open(gp, encoding='utf-8') as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            games.append(g)
    # label game_id indexes the PGN and the two are not positionally aligned
    rows = [r for r in rows if 0 <= r.get('game_id', -1) < len(games)]
    for k in range(nsh):
        part = rows[k::nsh]
        with open('%s_p%d_games.pgn' % (pre, k), 'w', encoding='utf-8') as fp, \
             open('%s_p%d_labels.jsonl' % (pre, k), 'w', encoding='utf-8') as fl:
            for j, r in enumerate(part):
                print(games[r['game_id']], file=fp, end='\n\n')
                r = dict(r); r['game_id'] = j
                fl.write(json.dumps(r) + '\n')
    print('  %-9s %d games -> %d shards' % (name, len(rows), nsh))
PYEOF

pids=()
for name in sparse moderate strong; do
  for k in $(seq 0 $((SHARDS - 1))); do
    pre="$OUT/sens_${name}_p${k}"
    [ -s "${pre}_labels.jsonl" ] || continue
    SELIERI_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      nohup python extract_features.py --pgn "${pre}_games.pgn" \
        --labels "${pre}_labels.jsonl" --out "${pre}_v2_features.jsonl" \
        --threads 2 --resume > "${pre}_extract.log" 2>&1 &
    pids+=($!)
  done
done
echo "  launched ${#pids[@]} extraction workers"
wait

echo
echo "=== merging shards"
for name in sparse moderate strong; do
  cat "$OUT"/sens_${name}_p*_v2_features.jsonl > "$OUT/sens_${name}_v2_features.jsonl" 2>/dev/null
  cat "$OUT"/sens_${name}_p*_labels.jsonl > "$OUT/sens_${name}_merged_labels.jsonl" 2>/dev/null
  n=$(wc -l < "$OUT/sens_${name}_v2_features.jsonl" | tr -d ' ')
  echo "  $name: $n games extracted"
done
echo "=== injection sensitivity corpus ready"
