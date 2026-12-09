#!/usr/bin/env python3
"""
maia3_sanity.py — Phase 0: is Maia-3's Elo conditioning genuinely active,
and does it remain active above 2000?

This gates a ~10 hour re-extraction, so it is worth being explicit. Maia-1 stops
at 1900 and Maia-2 collapses everything at or above 2000 into a single bucket —
exactly the range the study's central claim lives in. Maia-3 advertises
SelfElo/OppoElo over 0-5000, but an advertised range is not evidence that the
model's behaviour actually varies across it.

Policy probabilities are read from Maia3UCIEngine.score_moves(), which returns
the masked softmax over legal moves. The UCI text interface prints cp/wdl from
the value head instead, so the probabilities are not available over stdio —
driving the engine class directly is what makes a proper policy channel
possible at all.

Checks, on real middlegame positions from the corpus:
  * policy is a normalised distribution over legal moves
  * it CHANGES with conditioning Elo (total-variation distance from 1200)
  * the change continues above 2000 rather than flattening
  * top-move choice actually reorders
"""

import argparse
import os
import sys

import chess
import chess.pgn
import numpy as np
import torch

import maia3.uci as U

ELOS = [1200, 1500, 1900, 2200, 2400, 2600]


def build_engine(model='maia3-5m', multipv=20):
    """Construct the engine the way the CLI does, without the stdio loop."""
    argv = ['--model', model]
    cfg = U.parse_args(argv) if hasattr(U, 'parse_args') else None
    if cfg is None:                       # fall back to the module's own parser
        import argparse as _a
        for name in ('build_argparser', '_build_parser', 'get_parser'):
            if hasattr(U, name):
                cfg = getattr(U, name)().parse_args(argv)
                break
    if cfg is None:
        raise SystemExit('could not construct a Maia3 config')
    eng = U.Maia3UCIEngine(cfg)
    eng.multipv = multipv
    eng.ensure_model_loaded()
    return eng


def policy_at(eng, board, elo):
    eng.board = board.copy()
    eng._reset_history()
    eng.self_elo = elo
    eng.oppo_elo = elo
    _mv, top = eng.score_moves()
    return {t['move'].uci() if hasattr(t['move'], 'uci') else str(t['move']):
            float(t['policy']) for t in top}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pgn', default='../study_data/real_2300_2500.pgn')
    ap.add_argument('--model', default='maia3-5m')
    ap.add_argument('--positions', type=int, default=8)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    pgn = args.pgn if os.path.isabs(args.pgn) else os.path.join(here, args.pgn)

    boards = []
    with open(pgn, encoding='utf-8') as f:
        while len(boards) < args.positions:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            b = g.board()
            for i, mv in enumerate(g.mainline_moves()):
                if i == 24:
                    boards.append(b.copy())
                    break
                b.push(mv)

    print(f'  {len(boards)} real middlegame positions, model={args.model}')
    eng = build_engine(args.model)

    tvs, tops, masses = [], [], []
    for b in boards:
        ref = policy_at(eng, b, ELOS[0])
        masses.append(sum(ref.values()))
        row_tv, row_top = [], []
        for e in ELOS:
            cur = policy_at(eng, b, e)
            keys = set(ref) | set(cur)
            row_tv.append(0.5 * sum(abs(cur.get(k, 0.0) - ref.get(k, 0.0))
                                    for k in keys))
            row_top.append(max(cur, key=cur.get) if cur else None)
        tvs.append(row_tv)
        tops.append(row_top)

    tv = np.array(tvs)
    print(f'  policy mass over top-{eng.multipv}: mean {np.mean(masses):.3f} '
          f'(<=1.0 by construction; near 1.0 means the tail is negligible)')
    print()
    print(f'  {"Elo":>6s}  {"mean TV vs 1200":>16s}  {"top move differs":>17s}')
    print('  ' + '-' * 46)
    for j, e in enumerate(ELOS):
        changed = sum(1 for r in tops if r[j] != r[0])
        print(f'  {e:6d}  {tv[:, j].mean():16.4f}  {changed:>10d}/{len(tops)}')

    lo = tv[:, [i for i, e in enumerate(ELOS) if 1200 < e <= 1900]]
    hi = tv[:, [i for i, e in enumerate(ELOS) if e > 2000]]
    print()
    print(f'  mean TV, 1500-1900 : {lo.mean():.4f}')
    print(f'  mean TV, 2200-2600 : {hi.mean():.4f}')
    print()
    if hi.mean() > 0.02 and hi.mean() > 0.9 * lo.mean():
        print('  VERDICT: conditioning REMAINS ACTIVE above 2000.')
        print('  Maia-3 can represent the high bands that Maia-1 (ceiling 1900)')
        print('  and Maia-2 (saturates >=2000) cannot. Re-extraction justified.')
    else:
        print('  VERDICT: conditioning FLATTENS above 2000. Maia-3 would add')
        print('  little over Maia-2 in the high bands; re-extraction is NOT')
        print('  justified on that basis alone.')


if __name__ == '__main__':
    main()
