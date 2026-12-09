#!/usr/bin/env bash
# dose_response.sh — reviewer request 5: how much assistance is needed before
# human-likeness features provide a meaningful advantage?
#
# The frozen sensitivity experiment varied three things at once (rate, engine
# depth, top-k) across three regimes on 120 games, which answers "is the result
# an artefact of the recipe" but cannot produce a dose-response curve: any
# difference between regimes could come from any of the three knobs.
#
# This holds the ENGINE POLICY FIXED at the corpus default (top-3, 30 cp cap,
# depth 12-22) and varies ONLY the assistance rate, at five levels, on 200
# games per level. That isolates intensity and gives a curve rather than three
# points.
#
# The existing three-regime result is untouched and remains the answer to the
# robustness question; this is an addition, not a replacement.
set -u
OUT=../study_data
BAND=${BAND:-real_2000_2200}
N=${N:-200}
SHARDS=${SHARDS:-2}
SRC="$OUT/${BAND}.pgn"
[ -s "$SRC" ] || { echo "missing $SRC"; exit 1; }

RATES="005 010 020 035 050"
rate_of () { case "$1" in
  005) echo 0.05;; 010) echo 0.10;; 020) echo 0.20;;
  035) echo 0.35;; 050) echo 0.50;; esac; }

echo "=== dose-response on $BAND, $N games per level, engine policy fixed"
echo "    rates: 0.05 0.10 0.20 0.35 0.50  (top-3, 30cp, depth 12-22)"

inject () {
  # Split declarations deliberately: `local a=$1 b="x${a}"` expands ${a} while
  # the whole local statement is being parsed, before the assignment takes
  # effect, which under `set -u` aborts with "unbound variable".
  local tag=$1
  local rate=$2
  local pre="dose_${tag}"
  if [ -s "$OUT/${pre}_labels.jsonl" ] && \
     [ "$(wc -l < "$OUT/${pre}_labels.jsonl" | tr -d ' ')" -ge "$N" ]; then
    echo "  skip $tag (already injected)"; return
  fi
  python inject_cheat.py --pgn "$SRC" --out-dir "$OUT" --prefix "$pre" \
      --cheat-frac 0.5 --rate "$rate" --topk 3 --max-loss-cp 30 \
      --depth-min 12 --depth-max 22 --limit "$N" --threads 2 --seed 42 \
      > "$OUT/${pre}_inject.log" 2>&1 || echo "  FAILED inject $tag"
}

echo "--- injecting five levels concurrently"
for t in $RATES; do inject "$t" "$(rate_of $t)" & done
wait
for t in $RATES; do
  c=0; [ -s "$OUT/dose_${t}_labels.jsonl" ] && \
    c=$(wc -l < "$OUT/dose_${t}_labels.jsonl" | tr -d ' ')
  echo "    rate $(rate_of $t): $c games"
done

echo
echo "--- sharding"
python - "$OUT" "$SHARDS" $RATES <<'PYEOF'
import json, os, sys
import chess.pgn
out, nsh, tags = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
for t in tags:
    pre = os.path.join(out, 'dose_' + t)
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
    # label game_id indexes the PGN; the two are not positionally aligned
    rows = [r for r in rows if 0 <= r.get('game_id', -1) < len(games)]
    for k in range(nsh):
        part = rows[k::nsh]
        with open('%s_p%d_games.pgn' % (pre, k), 'w', encoding='utf-8') as fp, \
             open('%s_p%d_labels.jsonl' % (pre, k), 'w', encoding='utf-8') as fl:
            for j, r in enumerate(part):
                print(games[r['game_id']], file=fp, end='\n\n')
                r = dict(r); r['game_id'] = j
                fl.write(json.dumps(r) + '\n')
    print('  %-4s %d games -> %d shards' % (t, len(rows), nsh))
PYEOF

echo
echo "--- extracting (max 8 concurrent workers)"
running () { python count_extractors.py; }
while true; do
  pending=0
  for t in $RATES; do
    for k in $(seq 0 $((SHARDS - 1))); do
      pre="$OUT/dose_${t}_p${k}"
      [ -s "${pre}_labels.jsonl" ] || continue
      want=$(wc -l < "${pre}_labels.jsonl" | tr -d ' ')
      have=0; [ -s "${pre}_v2_features.jsonl" ] && \
        have=$(wc -l < "${pre}_v2_features.jsonl" | tr -d ' ')
      [ "$have" -ge "$want" ] && continue
      pending=$((pending + 1))
      [ "$(python count_extractors.py "dose_${t}_p${k}_games.pgn")" -gt 0 ] && continue
      n=$(running); [ "$n" -ge 8 ] && continue
      echo "$(date +%H:%M:%S) launch dose_${t}_p${k} ($have/$want, running=$n)"
      SELIERI_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        nohup python extract_features.py --pgn "${pre}_games.pgn" \
          --labels "${pre}_labels.jsonl" --out "${pre}_v2_features.jsonl" \
          --threads 2 --resume > "${pre}_extract.log" 2>&1 &
      sleep 4
    done
  done
  [ "$pending" -eq 0 ] && break
  sleep 120
done

echo
echo "--- merging"
for t in $RATES; do
  cat "$OUT"/dose_${t}_p*_v2_features.jsonl > "$OUT/dose_${t}_v2_features.jsonl" 2>/dev/null
  n=$(wc -l < "$OUT/dose_${t}_v2_features.jsonl" | tr -d ' ')
  echo "  rate $(rate_of $t): $n games extracted"
done
echo "=== dose-response corpus complete"
