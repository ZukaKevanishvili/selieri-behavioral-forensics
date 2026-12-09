#!/usr/bin/env python3
"""
generate_matched.py — synthetic self-play with contextual confounds matched.

WHY THIS EXISTS
---------------
The first synthetic arm (generate_games.py) is distinguishable from real play at
AUC 0.99, but a diversity audit showed trajectories are NOT the cause: zero
duplicate games, 100% unique trajectories at 10/20/40 plies — more diverse than
real games, which share opening theory. Two construction artifacts explain it
instead, and both were mine:

  OPENINGS. A hardcoded five-move book produced a near-flat first-move
  distribution: b2b3 208, c2c4 205, d2d4 204, e2e4 194. Real play is heavily
  skewed: e2e4 809 (60%), d2d4 341 (25%), across 17 distinct first moves.
  b2b3 was the most common synthetic opening and appears in ~1% of real games.

  PAIRINGS. Every synthetic game was a mirror match — 1000/1000 identical
  strengths — against 12/1359 (1%) in real play. Any feature reflecting rating
  asymmetry separates the populations immediately, and the Maia ladder profile
  is exactly such a feature.

Until those are matched, the 0.99 separability is not evidence about Maia's
behavioural fidelity. This arm removes both confounds so the residual gap can be
attributed to play rather than context.

HOW
---
  * Each game opens with a real human prefix (8-12 plies) taken from a DONOR
    pool fetched from a different month than any evaluation shard, so no donor
    game can also be an evaluation game. Maia then plays both sides to the end.
  * Strengths are drawn from the empirical (WhiteElo, BlackElo) pairs observed
    in the matching real band, then mapped to the nearest available Maia level,
    preserving the real Elo-gap distribution rather than forcing mirror matches.

The original arm is preserved as the unmatched baseline; this writes gen2_*.

CEILING NOTE: the ladder stops at 1900, so for the 2300-2500 band both sides map
to 1900 and the gap necessarily collapses. That is reported, not hidden.

Usage
-----
  python generate_matched.py --band 1100_1300 --n 200 \
      --out ../study_data/gen2_1100_1300.pgn
"""

import argparse
import json
import os
import random
import sys
import time

import chess
import chess.pgn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features import MaiaLadder, MAIA_LEVELS  # noqa: E402
from generate_games import sample_policy, _count_lines, _trim_pgn  # noqa: E402


def nearest_level(elo):
    return min(MAIA_LEVELS, key=lambda lv: abs(lv - elo))


# The ladder stops at 1900. Any sampled rating above roughly that point is
# CLIPPED to maia-1900, so the resulting game is maia-1900 self-play carrying a
# higher number in its PGN headers. That is a generator-support failure, not a
# rating-gap matching failure: writing 2400 into the metadata does not make the
# policy a 2400 policy, and a shard built that way must never be described as
# "high-Elo matched".
#
# Games are therefore tagged with how far out of support they are, and the
# caller decides whether to keep them. Nothing downstream should read a clipped
# shard as evidence about play at the labelled strength.
LADDER_MAX = max(MAIA_LEVELS)
SUPPORT_SLACK = 100          # a 1950 request on a 1900 net is defensible


def support_status(w_elo, b_elo):
    over = max(w_elo, b_elo) - (LADDER_MAX + SUPPORT_SLACK)
    if over <= 0:
        return 'IN_SUPPORT', 0
    return 'OUT_OF_GENERATOR_SUPPORT', int(over)


def load_prefixes(pgn_path, lo_ply, hi_ply, rng):
    """Real opening prefixes: list of (uci list, source site)."""
    out = []
    with open(pgn_path, encoding='utf-8') as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            mv = list(g.mainline_moves())
            if len(mv) < hi_ply + 10:
                continue
            k = rng.randint(lo_ply, hi_ply)
            out.append(([m.uci() for m in mv[:k]], g.headers.get('Site', '')))
    return out


def load_pairs(meta_path):
    """Empirical (white_elo, black_elo) pairs from the matching real band."""
    pairs = []
    with open(meta_path, encoding='utf-8') as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            w, b = r.get('white_elo'), r.get('black_elo')
            if isinstance(w, int) and isinstance(b, int):
                pairs.append((w, b))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--band', required=True, help='e.g. 1100_1300')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--lc0', default='../Lc0/lc0.exe')
    ap.add_argument('--maia-dir', default='../maia_weights')
    ap.add_argument('--prefix-min', type=int, default=8)
    ap.add_argument('--prefix-max', type=int, default=12)
    ap.add_argument('--max-plies', type=int, default=140)
    ap.add_argument('--keep-max-plies', type=int, default=110)
    ap.add_argument('--min-plies', type=int, default=40)
    ap.add_argument('--resign-q', type=float, default=-0.945)
    ap.add_argument('--resign-q-spread', type=float, default=0.035)
    ap.add_argument('--resign-plies', type=int, default=4)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--allow-out-of-support', action='store_true',
                    help='generate even when the sampled ratings exceed what the '
                         'Maia ladder can represent. Off by default: a band '
                         'built this way is maia-1900 self-play wearing a '
                         'higher label, and must not be read as evidence about '
                         'play at that strength.')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    rel = lambda p: p if os.path.isabs(p) else os.path.join(here, p)
    dd = rel(args.data_dir)
    rng = random.Random(args.seed)

    donor = os.path.join(dd, 'donors', f'donor_{args.band}.pgn')
    meta = os.path.join(dd, f'real_{args.band}_meta.jsonl')
    for p in (donor, meta):
        if not os.path.isfile(p):
            raise SystemExit(f'missing: {p}')

    prefixes = load_prefixes(donor, args.prefix_min, args.prefix_max, rng)
    pairs = load_pairs(meta)
    if not prefixes or not pairs:
        raise SystemExit('empty donor prefixes or rating pairs')
    # How much of this band can the generator actually represent?
    oos = sum(1 for w, b in pairs
              if support_status(w, b)[0] == 'OUT_OF_GENERATOR_SUPPORT')
    frac_oos = oos / len(pairs)
    print(f'[generate_matched] band={args.band}  '
          f'{len(prefixes)} donor prefixes, {len(pairs)} empirical pairings')
    print(f'  ladder max = {LADDER_MAX}; {frac_oos:.0%} of sampled pairings '
          f'exceed it')
    if frac_oos > 0.5 and not args.allow_out_of_support:
        raise SystemExit(
            f'  REFUSING: {frac_oos:.0%} of this band is beyond the generator\'s\n'
            f'  support. Maia tops out at {LADDER_MAX}, so these games would be\n'
            f'  maia-{LADDER_MAX} self-play labelled as {args.band}. Generate a\n'
            f'  high-Elo arm with a model that supports the range (Maia-3), or\n'
            f'  pass --allow-out-of-support and treat the shard as unsupported.')

    ladder = MaiaLadder(rel(args.lc0), rel(args.maia_dir))

    meta_out = os.path.splitext(args.out)[0] + '_meta.jsonl'
    done_n = _count_lines(meta_out)
    if done_n:
        _trim_pgn(args.out, done_n)
        print(f'  resuming: {done_n} already generated')
    mode = 'a' if done_n else 'w'

    kept = done_n
    gaps_real, gaps_syn = [], []
    t0 = time.time()
    try:
        with open(args.out, mode, encoding='utf-8') as fp, \
             open(meta_out, mode, encoding='utf-8') as fm:
            attempts = 0
            while kept < args.n and attempts < args.n * 8:
                attempts += 1
                w_elo, b_elo = rng.choice(pairs)
                status, over = support_status(w_elo, b_elo)
                lv = {chess.WHITE: nearest_level(w_elo),
                      chess.BLACK: nearest_level(b_elo)}

                pre_uci, donor_site = rng.choice(prefixes)
                board = chess.Board()
                ok = True
                for u in pre_uci:
                    mv = chess.Move.from_uci(u)
                    if mv not in board.legal_moves:
                        ok = False
                        break
                    board.push(mv)
                if not ok:
                    continue
                n_prefix = board.ply()

                resigned = None
                streak = {chess.WHITE: 0, chess.BLACK: 0}
                rq = {c: rng.uniform(args.resign_q - args.resign_q_spread,
                                     args.resign_q + args.resign_q_spread)
                      for c in (chess.WHITE, chess.BLACK)}
                while (not board.is_game_over(claim_draw=True)
                       and board.ply() < args.max_plies):
                    turn = board.turn
                    pol_all = ladder.policy(board.fen())
                    q = ladder.last_q.get(lv[turn])
                    if q is not None and q <= rq[turn]:
                        streak[turn] += 1
                        if streak[turn] >= args.resign_plies:
                            resigned = turn
                            break
                    else:
                        streak[turn] = 0
                    pol = pol_all.get(lv[turn], {})
                    legal = {m.uci() for m in board.legal_moves}
                    pol = {u: p for u, p in pol.items() if u in legal}
                    u = sample_policy(pol, rng, args.temperature)
                    if u is None:
                        break
                    board.push(chess.Move.from_uci(u))

                n = len(board.move_stack)
                if n < args.min_plies:
                    continue
                if resigned is None and n >= args.max_plies \
                        and not board.is_game_over(claim_draw=True):
                    continue
                if n > args.keep_max_plies:
                    continue

                game = chess.pgn.Game()
                game.headers['Event'] = (
                    f'Matched Maia self-play '
                    f'({lv[chess.WHITE]} vs {lv[chess.BLACK]}, '
                    f'real {n_prefix}-ply prefix)'
                    + ('' if status == 'IN_SUPPORT'
                       else f' [{status}: +{over} over ladder]'))
                game.headers['Site'] = f'gen2-{args.band}-{kept}'
                game.headers['White'] = f'maia_{lv[chess.WHITE]}'
                game.headers['Black'] = f'maia_{lv[chess.BLACK]}'
                # carry the sampled HUMAN ratings, not the Maia level, so the
                # band and Elo-gap distributions match the real corpus
                game.headers['WhiteElo'] = str(w_elo)
                game.headers['BlackElo'] = str(b_elo)
                game.headers['TimeControl'] = '-'
                game.headers['Result'] = ('0-1' if resigned == chess.WHITE else
                                          '1-0' if resigned == chess.BLACK else
                                          board.result(claim_draw=True))
                game.headers['Termination'] = 'Normal'
                node = game
                for mv in board.move_stack:
                    node = node.add_variation(mv)
                print(game, file=fp, end='\n\n')
                fm.write(json.dumps({
                    'game_id': kept, 'site': game.headers['Site'],
                    'white': game.headers['White'], 'black': game.headers['Black'],
                    'white_elo': w_elo, 'black_elo': b_elo,
                    'white_level': lv[chess.WHITE], 'black_level': lv[chess.BLACK],
                    'time_control': '-', 'time_class': 'synthetic-matched',
                    'result': game.headers['Result'], 'termination': 'Normal',
                    'plies': n, 'prefix_plies': n_prefix,
                    'donor_site': donor_site, 'eco': '',
                    'source': 'synthetic-matched', 'band': args.band,
                    'support': status, 'elo_over_ladder': over,
                }) + '\n')
                fp.flush(); fm.flush()
                gaps_real.append(w_elo - b_elo)
                gaps_syn.append(lv[chess.WHITE] - lv[chess.BLACK])
                kept += 1
                if kept % 20 == 0:
                    el = time.time() - t0
                    print(f'    {kept}/{args.n}  [{el:.0f}s, '
                          f'{el/max(kept-done_n,1):.1f}s/game]')
    finally:
        ladder.close()

    print(f'\n  generated {kept} -> {args.out}')
    if gaps_real:
        import statistics as st
        print(f'  sampled human Elo gap : mean {st.mean(gaps_real):+.1f}  '
              f'sd {st.pstdev(gaps_real):.1f}')
        print(f'  realised Maia gap     : mean {st.mean(gaps_syn):+.1f}  '
              f'sd {st.pstdev(gaps_syn):.1f}')
        clipped = sum(1 for g in gaps_syn if g == 0) / len(gaps_syn)
        print(f'  mirror-match rate     : {clipped:.0%}  '
              f'(1.0 would mean the ceiling collapsed every gap)')


if __name__ == '__main__':
    main()
