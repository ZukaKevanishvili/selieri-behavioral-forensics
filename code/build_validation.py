#!/usr/bin/env python3
"""
build_validation.py — the real-suspicion validation set, built from source.

Games played by accounts Lichess later closed for a terms-of-service breach.
This is the study's only contact with ground truth: a detector trained purely on
synthetic injection should rank these players above matched controls.

Built from the ORIGINAL fetched PGNs rather than carved out of the injected
shards, for two reasons:

  * split_banned.py moves rows out of the shards, so a second run finds nothing
    left and writes an empty file over a good one. That happened.
  * More importantly, 52 of the 119 games it had moved were also carrying
    SYNTHETIC cheat moves. Injecting fake cheating into a game you intend to use
    as real-suspicion evidence is incoherent — the label would no longer mean
    "this player was sanctioned", it would mean "we edited this game".

So these games are taken untouched: eval_uci is exactly what was played, and no
move carries an injected label.

Labels here are GAME-level and per side. `game_target_white/black` is 1 for a
side whose account was later closed. Per-move labels stay zero throughout —
which side cheated in which game is knowable only at account level, and which
MOVES were assisted is not knowable at all.

Caveats that must travel with any result computed on this set:
  * tosViolation covers every ToS breach, not only engine use
  * it is per account, not per game — a sanctioned player's games are not all
    cheated
  * the ban postdates the game by years

Usage
-----
  python build_validation.py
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
    ap.add_argument('--banned', default='banned_players.json')
    ap.add_argument('--prefix', default='validation_banned')
    ap.add_argument('--max-plies', type=int, default=110,
                    help='same cap as the training corpus, for comparability')
    ap.add_argument('--min-plies', type=int, default=40)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(here, args.data_dir)
    banned = set(json.load(open(os.path.join(dd, args.banned), encoding='utf-8'))['flagged'])
    print(f'  {len(banned)} flagged accounts')

    out_pgn = os.path.join(dd, f'{args.prefix}_games.pgn')
    out_lbl = os.path.join(dd, f'{args.prefix}_labels.jsonl')

    kept = 0
    per_band = {}
    with open(out_pgn, 'w', encoding='utf-8') as fp, \
         open(out_lbl, 'w', encoding='utf-8') as fl:
        for meta_path in sorted(glob.glob(os.path.join(dd, 'real_*_meta.jsonl'))):
            band = os.path.basename(meta_path).replace('_meta.jsonl', '')
            pgn_path = os.path.join(dd, f'{band}.pgn')
            if not os.path.isfile(pgn_path):
                continue

            metas = []
            with open(meta_path, encoding='utf-8') as f:
                for line in f:
                    try:
                        metas.append(json.loads(line))
                    except Exception:
                        pass

            n_band = 0
            with open(pgn_path, encoding='utf-8') as f:
                for i, m in enumerate(metas):
                    g = chess.pgn.read_game(f)
                    if g is None:
                        break
                    w = (m.get('white') or '').lower()
                    b = (m.get('black') or '').lower()
                    w_flag = w in banned
                    b_flag = b in banned
                    if not (w_flag or b_flag):
                        continue

                    moves = list(g.mainline_moves())
                    n = len(moves)
                    if not (args.min_plies <= n <= args.max_plies):
                        continue

                    board = g.board()
                    sides = []
                    for mv in moves:
                        sides.append('W' if board.turn == chess.WHITE else 'B')
                        board.push(mv)

                    print(g, file=fp, end='\n\n')
                    fl.write(json.dumps({
                        'game_id': kept,
                        'site': m.get('site', ''),
                        'white_elo': m.get('white_elo'),
                        'black_elo': m.get('black_elo'),
                        'time_control': m.get('time_control', ''),
                        'result': m.get('result', ''),
                        'moves_count': n,
                        'Side': sides,
                        'phase': 'suspect',
                        'source': 'validation',
                        'band': band,
                        # untouched game: score exactly what was played
                        'eval_uci': [mv.uci() for mv in moves],
                        # per-move assistance is not knowable, so no move is
                        # labelled; the target lives at side level
                        'white_labels': [0] * n,
                        'black_labels': [0] * n,
                        'cheat_moves_white': 0,
                        'cheat_moves_black': 0,
                        'game_target_white': int(w_flag),
                        'game_target_black': int(b_flag),
                        'banned_side': ([c for c, fl_ in (('white', w_flag),
                                                          ('black', b_flag)) if fl_]),
                    }) + '\n')
                    kept += 1
                    n_band += 1
            per_band[band] = n_band
            print(f'  {band:20s} {n_band:4d} suspect games')

    print()
    print(f'  {kept} games -> {out_pgn}')
    print(f'  labels     -> {out_lbl}')
    print()
    print('  Each game yields two (game, side) examples: the sanctioned account')
    print('  is the positive, the opponent a matched control from the same game.')


if __name__ == '__main__':
    main()
