#!/usr/bin/env python3
"""
generate_games.py — synthetic games at a chosen human strength, played by Maia
at nodes=1 with moves sampled from the policy head.

Why not reuse the pilot's data_generator.py:
  1. It drives Maia with 1.0 s of MCTS. Maia models human move choice through its
     policy head at a single node; putting search on top makes it play stronger
     and less human, which destroys the property being modelled.
  2. It only ever used maia-1900, so it cannot cover a range of playing levels.
  3. It injects cheat moves as Stockfish's top move at a fixed 0.4 s, which is
     the same deterministic-engine leak that had to be removed from
     inject_cheat.py (injected moves were SF rank 1 essentially always).

This script therefore generates **clean games only**. Cheat labels are added
afterwards by running inject_cheat.py over the output, exactly as for real
Lichess games, so the injection methodology is identical across both sources and
"synthetic" is never confounded with "how cheating was introduced".

Move choice samples from Maia's policy rather than taking the argmax: argmax at
one node is deterministic and would produce near-identical games. Sampling is
also how Maia is meant to be read — the policy *is* the model of which move a
human of that rating plays.

Output matches fetch_lichess.py so the rest of the pipeline is unchanged:
a PGN plus a `_meta.jsonl`, with WhiteElo/BlackElo set to the Maia level.

Usage
-----
  python generate_games.py --level 1500 --n 200 --out ../study_data/gen_1500.pgn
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
from extract_features import MaiaLadder  # noqa: E402

# A short book keeps openings varied without needing a polyglot file.
BOOK = {
    'start': [('e2e4', .34), ('d2d4', .30), ('g1f3', .18), ('c2c4', .13), ('b2b3', .05)],
}


def _count_pgn_games(path):
    """Number of complete games already written to a PGN."""
    if not os.path.isfile(path):
        return 0
    n = 0
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith('[Event '):
                n += 1
    return n


def _count_lines(path):
    if not os.path.isfile(path):
        return 0
    with open(path, encoding='utf-8', errors='replace') as f:
        return sum(1 for _ in f)


def _trim_pgn(path, keep):
    """Truncate a PGN to its first `keep` games.

    The sidecar record is written after the PGN entry, so an interrupted run can
    leave the PGN one game ahead of the sidecar. Trimming keeps the two exactly
    in step, which is what makes appending safe.
    """
    if not os.path.isfile(path) or keep < 0:
        return
    out, n = [], 0
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith('[Event '):
                n += 1
                if n > keep:
                    break
            out.append(line)
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(out)


def sample_policy(pol, rng, temperature=1.0, top_p=1.0):
    """Sample a move from a {uci: prob} policy."""
    items = [(u, p) for u, p in pol.items() if p > 0]
    if not items:
        return None
    items.sort(key=lambda kv: -kv[1])
    if top_p < 1.0:
        cum, keep = 0.0, []
        for u, p in items:
            keep.append((u, p))
            cum += p
            if cum >= top_p:
                break
        items = keep
    if temperature != 1.0:
        items = [(u, p ** (1.0 / max(temperature, 1e-6))) for u, p in items]
    tot = sum(p for _, p in items)
    if tot <= 0:
        return None
    r = rng.random() * tot
    acc = 0.0
    for u, p in items:
        acc += p
        if r <= acc:
            return u
    return items[-1][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--level', type=int, required=True,
                    help='Maia level, e.g. 1100 1200 ... 1900')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lc0', default='../Lc0/lc0.exe')
    ap.add_argument('--maia-dir', default='../maia_weights')
    ap.add_argument('--max-plies', type=int, default=140,
                    help='hard stop; games reaching it are DISCARDED, not truncated')
    ap.add_argument('--keep-max-plies', type=int, default=110,
                    help='only keep games that finished within this many plies, '
                         'matching the rule applied to real games at fetch')
    ap.add_argument('--min-plies', type=int, default=40)
    ap.add_argument('--resign-q', type=float, default=-0.945,
                    help='centre of the per-game resignation threshold')
    ap.add_argument('--resign-q-spread', type=float, default=0.035,
                    help='half-width of the per-game threshold range; players '
                         'differ in when they resign and a single value gives '
                         'an unnaturally narrow length distribution')
    ap.add_argument('--resign-plies', type=int, default=4,
                    help='consecutive own-moves below threshold before resigning')
    ap.add_argument('--temperature', type=float, default=1.0,
                    help='1.0 = sample straight from the policy (recommended)')
    ap.add_argument('--top-p', type=float, default=1.0)
    # Only the very first ply is drawn from the book. Everything after it is
    # sampled straight from Maia's policy: that distribution is already the
    # model of what a human of this rating plays, and sampling it over a
    # ~100-ply game gives ample diversity on its own. Flattening it with a
    # temperature produced moves no 1500 plays (2.Kd2, early Bh3, Bxf1 Kxf1
    # appeared in testing), which is exactly the provenance giveaway that
    # synthetic games must not have.
    ap.add_argument('--book-plies', type=int, default=1,
                    help='opening plies drawn from the first-move book')
    ap.add_argument('--book-temperature', type=float, default=1.0,
                    help='leave at 1.0; raising it degrades opening plausibility')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    rel = lambda p: p if os.path.isabs(p) else os.path.join(here, p)
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    print(f'[generate_games] maia-{args.level} @ nodes=1, sampled policy, n={args.n}')
    ladder = MaiaLadder(rel(args.lc0), rel(args.maia_dir), levels=[args.level])

    meta_path = os.path.splitext(args.out)[0] + '_meta.jsonl'

    # Resume: the meta file is authoritative; trim the PGN back to match.
    done_n = _count_lines(meta_path)
    if done_n:
        _trim_pgn(args.out, done_n)
        print(f'  resuming: {done_n} games already generated')
    mode = 'a' if done_n else 'w'

    kept = done_n
    t0 = time.time()
    try:
        with open(args.out, mode, encoding='utf-8') as fp, \
             open(meta_path, mode, encoding='utf-8') as fm:
            attempts = 0
            while kept < args.n and attempts < args.n * 8:
                attempts += 1
                board = chess.Board()
                # Opening variety comes from sampling the policy at a higher
                # temperature, never from uniform-random legal moves: random
                # moves produce lines no human plays (1.e4 Nh6, 1.c4 b5 showed
                # up immediately in testing), which would make synthetic games
                # trivially separable from real ones on provenance alone.
                for _ in range(args.book_plies):
                    if board.ply() == 0:
                        ucis = [u for u, _w in BOOK['start']
                                if chess.Move.from_uci(u) in board.legal_moves]
                        if ucis:
                            board.push(chess.Move.from_uci(rng.choice(ucis)))
                            continue
                    pol = ladder.policy(board.fen()).get(args.level, {})
                    legal = {m.uci() for m in board.legal_moves}
                    pol = {u: p for u, p in pol.items() if u in legal}
                    uci = sample_policy(pol, rng, args.book_temperature, args.top_p)
                    if uci is None:
                        break
                    board.push(chess.Move.from_uci(uci))

                # Humans resign lost positions; self-play that plays every game
                # to mate runs about 35% longer than real games (mean 112 plies
                # vs 80), and length alone would then give away synthetic
                # provenance. Resign on a sustained hopeless evaluation, read
                # free from the same nodes=1 call that gives the policy.
                resigned = None
                streak = {chess.WHITE: 0, chess.BLACK: 0}
                # this game's players each have their own tolerance
                rq = {c: rng.uniform(args.resign_q - args.resign_q_spread,
                                     args.resign_q + args.resign_q_spread)
                      for c in (chess.WHITE, chess.BLACK)}
                while not board.is_game_over(claim_draw=True) and board.ply() < args.max_plies:
                    turn = board.turn
                    pol_all = ladder.policy(board.fen())
                    q = ladder.last_q.get(args.level)
                    if q is not None and q <= rq[turn]:
                        streak[turn] += 1
                        if streak[turn] >= args.resign_plies:
                            resigned = turn
                            break
                    else:
                        streak[turn] = 0

                    pol = pol_all.get(args.level, {})
                    legal = {m.uci() for m in board.legal_moves}
                    pol = {u: p for u, p in pol.items() if u in legal}
                    uci = sample_policy(pol, rng, args.temperature, args.top_p)
                    if uci is None:
                        break
                    board.push(chess.Move.from_uci(uci))

                if board.ply() < args.min_plies:
                    continue
                # A game sitting exactly at the cap did not end, it was cut off.
                # Real games in the corpus all finished inside the cap, so
                # keeping truncated ones would put a 19-25% spike at exactly 110
                # plies against 0.8% for real games — provenance, not chess.
                if resigned is None and board.ply() >= args.max_plies \
                        and not board.is_game_over(claim_draw=True):
                    continue
                if board.ply() > args.keep_max_plies:
                    continue

                game = chess.pgn.Game()
                game.headers['Event'] = f'Maia-{args.level} self-play (nodes=1, sampled policy)'
                game.headers['Site'] = f'gen-{args.level}-{kept}'
                game.headers['White'] = f'maia_{args.level}_A'
                game.headers['Black'] = f'maia_{args.level}_B'
                game.headers['WhiteElo'] = str(args.level)
                game.headers['BlackElo'] = str(args.level)
                game.headers['TimeControl'] = '-'
                if resigned is not None:
                    game.headers['Result'] = '0-1' if resigned == chess.WHITE else '1-0'
                    game.headers['Termination'] = 'Normal'
                else:
                    game.headers['Result'] = board.result(claim_draw=True)
                game.headers['Termination'] = 'Normal'
                node = game
                for mv in board.move_stack:
                    node = node.add_variation(mv)

                print(game, file=fp, end='\n\n')
                fm.write(json.dumps({
                    'game_id': kept, 'site': game.headers['Site'],
                    'white': game.headers['White'], 'black': game.headers['Black'],
                    'white_elo': args.level, 'black_elo': args.level,
                    'time_control': '-', 'time_class': 'synthetic',
                    'result': game.headers['Result'], 'termination': 'Normal',
                    'plies': len(board.move_stack), 'eco': '',
                    'source': 'synthetic', 'maia_level': args.level,
                }) + '\n')
                fp.flush()
                fm.flush()
                kept += 1
                if kept % 20 == 0:
                    el = time.time() - t0
                    print(f'    {kept}/{args.n}  [{el:.0f}s, {el/kept:.1f}s/game]')
    finally:
        ladder.close()

    print(f'\n  generated {kept} games -> {args.out}')
    print(f'  meta: {meta_path}')


if __name__ == '__main__':
    main()
