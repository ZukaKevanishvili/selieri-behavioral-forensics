#!/usr/bin/env python3
"""
repair_shards.py — remove duplicate games, keeping PGN and labels in step.

What went wrong: split_banned.py deletes flagged games from the middle of a
label file, which left each real shard below the target count. build_corpus.sh
read "below target" as "incomplete" and re-ran injection; inject_cheat.py's
resume then skipped N source games assuming the labels were a prefix, landed
past games it had never injected, and re-injected games already present. Result:
9, 13, 16, 20 and 46 duplicates across the five real shards, and the split
silently undone.

Both underlying causes are now fixed — resume keys on Site URL rather than a
count, and split_banned.py writes a `.final` marker the build honours. This
repairs the shards already damaged.

IMPORTANT: extract_features.py pairs a label row with a PGN game by POSITION
(the nth game in the file carries game_id n). So the PGN has to be rewritten
alongside the labels; renumbering labels alone would silently pair every game
with the wrong features.
"""

import argparse
import glob
import json
import os

import chess.pgn


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(here, args.data_dir)

    total_removed = 0
    for lbl in sorted(glob.glob(os.path.join(dd, '*_inj_labels.jsonl'))):
        base = os.path.basename(lbl).replace('_inj_labels.jsonl', '')
        pgn = os.path.join(dd, f'{base}_inj_games.pgn')
        if not os.path.isfile(pgn):
            print(f'  {base:20s} SKIP (no pgn)')
            continue

        rows = []
        with open(lbl, encoding='utf-8') as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass

        games = []
        with open(pgn, encoding='utf-8') as f:
            while True:
                g = chess.pgn.read_game(f)
                if g is None:
                    break
                games.append(g)

        seen, keep = set(), []
        for r in rows:
            key = r.get('site') or f"gid:{r.get('game_id')}"
            if key in seen:
                continue
            gid = r.get('game_id')
            if not isinstance(gid, int) or not (0 <= gid < len(games)):
                continue
            g = games[gid]
            # the label's own site must agree with the game it points at,
            # otherwise the pairing was already broken and the row is dropped
            if r.get('site') and g.headers.get('Site', '') != r['site']:
                continue
            seen.add(key)
            keep.append((r, g))

        removed = len(rows) - len(keep)
        total_removed += removed

        with open(lbl, 'w', encoding='utf-8') as fl, \
             open(pgn, 'w', encoding='utf-8') as fp:
            for i, (r, g) in enumerate(keep):
                r['game_id'] = i
                fl.write(json.dumps(r) + '\n')
                print(g, file=fp, end='\n\n')

        flag = 'deduped' if removed else 'clean'
        print(f'  {base:20s} {len(rows):4d} -> {len(keep):4d}  ({removed} removed, {flag})')

    print(f'\n  total rows removed: {total_removed}')
    print('  PGN and labels rewritten together, so positional pairing holds.')


if __name__ == '__main__':
    main()
