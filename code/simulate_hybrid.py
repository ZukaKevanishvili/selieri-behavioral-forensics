#!/usr/bin/env python3
"""
simulate_hybrid.py — fully played-out games with a hybrid cheater.

Why this exists alongside inject_cheat.py
-----------------------------------------
inject_cheat.py builds *matched counterfactual pairs*: the real game is left
untouched and an engine move is scored in place of the human's at selected
plies. That is exact for the per-move question ("was this move engine-chosen?"),
because every position is genuinely human. But the substituted move is never
played, so the game's course is unchanged — which means cheat and clean games
have identical position trajectories, and every game-level consequence of
cheating is nulled by construction:

  * the evaluation curve never bends the way a cheater's does
  * the cheater never escapes a lost position
  * results, game lengths and accuracy trends carry no signal
  * crucially, the OPPONENT never reacts to a cheat move

So the per-game arm there can only aggregate move-level evidence.

This script produces the complementary arm: a hybrid cheater who *actually
plays* engine moves, against an opponent who genuinely responds to them, with
the whole game recorded as a legal PGN. Game-level models trained on this see
real trajectory effects.

The price is that both players are models rather than humans, so these games are
synthetic. That was fatal in the pilot; it is tolerable now because the three
defects that made the pilot's simulated games worthless are fixed:

  1. Maia runs at nodes=1 from the policy head — an actual human model. The
     pilot drove it with 1.0 s of MCTS, which makes it play stronger and less
     human and destroys the property being modelled.
  2. Any rating level, and the two sides may differ. The pilot was maia-1900
     against maia-1900 only.
  3. Cheat moves use jittered depth and top-k sampling. The pilot always played
     Stockfish's top move at a fixed 0.4 s, which made "SF rank == 1" a perfect
     label — the study would have measured the injector, not cheating.

Output format is identical to inject_cheat.py (PGN + `_labels.jsonl` with
full-ply label arrays and `eval_uci`), so feature extraction and training need
no changes. Here `eval_uci` is simply the move actually played, because the
cheat move really was played — there is no counterfactual.

Usage
-----
  python simulate_hybrid.py --white-level 1500 --black-level 1500 \
      --n 200 --cheat-frac 0.5 \
      --out ../study_data/hybrid_1500.pgn
"""

import argparse
import json
import os
import random
import sys
import time

import math

import chess
import chess.engine
import chess.pgn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features import MaiaLadder  # noqa: E402
from generate_games import sample_policy, BOOK, _count_lines, _trim_pgn  # noqa: E402
from extract_features import (sharpness_from_wdl_counts,  # noqa: E402
                              wdl_counts_for_pov)


def wdl_expected(c):
    """Expected score (W + D/2) from WDL counts."""
    if not c:
        return None
    tot = sum(c)
    return (c[0] + 0.5 * c[1]) / tot if tot else None


def wdl_entropy(c):
    """Shannon entropy in bits over (W, D, L); max log2(3) = 1.585.

    High entropy means the outcome is genuinely open, which is when a player
    tempted to cheat has most to gain from consulting.
    """
    if not c:
        return 0.0
    tot = sum(c)
    if not tot:
        return 0.0
    h = 0.0
    for x in c:
        q = x / tot
        if q > 0:
            h -= q * math.log(q, 2)
    return h


def cp_of(info, side):
    try:
        sc = info['score'].pov(side)
    except Exception:
        return None
    if sc.is_mate():
        return 2000 if (sc.mate() or 0) > 0 else -2000
    return sc.score()


def play_game(ladder, sf, args, rng, w_level, b_level, cheat):
    """Play one game out. Returns (board, labels_white, labels_black, cheater)."""
    board = chess.Board()
    levels = {chess.WHITE: w_level, chess.BLACK: b_level}
    cheater = rng.choice([chess.WHITE, chess.BLACK]) if cheat else None
    lw, lb = [], []

    # first ply from the book for opening variety
    ucis = [u for u, _w in BOOK['start']
            if chess.Move.from_uci(u) in board.legal_moves]
    if ucis:
        board.push(chess.Move.from_uci(rng.choice(ucis)))
        lw.append(0)

    n_cheat = 0
    cheating = False        # currently consulting the engine
    cheat_started = False   # has consulted at least once this game
    resigned = None
    streak = {chess.WHITE: 0, chess.BLACK: 0}
    rq = {c: rng.uniform(args.resign_q - args.resign_q_spread,
                         args.resign_q + args.resign_q_spread)
          for c in (chess.WHITE, chess.BLACK)}
    while not board.is_game_over(claim_draw=True) and board.ply() < args.max_plies:
        turn = board.turn
        played_engine = False
        mv = None

        # Maia's policy call also yields the root evaluation, so resignation is
        # free. Without it every hybrid game runs to the ply cap: a first test
        # produced 110, 103, 107, 110, 110, 110 — five of six truncated, which
        # would identify synthetic games by length alone.
        pol_all = ladder.policy(board.fen())
        q = ladder.last_q.get(levels[turn])
        if q is not None and q <= rq[turn]:
            streak[turn] += 1
            if streak[turn] >= args.resign_plies:
                resigned = turn
                break
        else:
            streak[turn] = 0

        if (cheater is not None and turn == cheater
                and board.ply() >= args.min_inject_ply):
            # One jittered-depth MultiPV probe supplies both the trigger inputs
            # and the move to play if the cheater consults.
            d = rng.randint(args.depth_min, args.depth_max)
            try:
                infos = sf.analyse(board, chess.engine.Limit(depth=d),
                                   multipv=args.topk)
                infos = [infos] if isinstance(infos, dict) else infos
            except Exception:
                infos = []
            heads, wdl_top = [], None
            for j, inf in enumerate(infos):
                pv = inf.get('pv') or []
                s = cp_of(inf, turn)
                if pv and s is not None:
                    heads.append((pv[0], s))
                if j == 0:
                    wdl_top = wdl_counts_for_pov(inf.get('wdl'), turn == chess.WHITE)

            if heads:
                s_best = heads[0][1]
                exp_score = (wdl_expected(wdl_top) if wdl_top
                             else 1.0 / (1.0 + 2.718281828 ** (-0.004 * s_best)))

                # Trigger, ported from data_generator.py. A cheater consults
                # when they are worse, when the position is sharp, or at a
                # genuinely uncertain moment — not uniformly at random.
                worse = exp_score <= (0.5 - args.worse_by_wdl)
                sharp = (sharpness_from_wdl_counts(wdl_top) or 0.0) >= args.sharp_thresh
                critical = (wdl_entropy(wdl_top) >= args.entropy_bits
                            and rng.random() < args.critical_prob)
                force = (not cheat_started) and board.ply() >= args.force_after_ply

                # State machine, also from data_generator.py: once switched on
                # the cheater keeps consulting until they are clearly winning,
                # then stops. That produces realistic BURSTS of assistance
                # rather than moves scattered independently through the game,
                # and it is what a real assisted player does — reach for the
                # engine in trouble, stop once safe.
                if cheating:
                    if s_best >= args.advantage_cp:
                        cheating = False
                elif worse or sharp or critical or force:
                    cheating = True

                if cheating:
                    pool = [(m_, s_) for m_, s_ in heads
                            if s_best - s_ <= args.max_loss_cp]
                    if pool:
                        wts = [args.topk_decay ** j for j in range(len(pool))]
                        mv = rng.choices(pool, weights=wts, k=1)[0][0]
                        played_engine = True
                        cheat_started = True
                        n_cheat += 1

        if mv is None:
            pol = pol_all.get(levels[turn], {})
            legal = {m.uci() for m in board.legal_moves}
            pol = {u: p for u, p in pol.items() if u in legal}
            uci = sample_policy(pol, rng, args.temperature)
            if uci is None:
                break
            mv = chess.Move.from_uci(uci)

        board.push(mv)
        (lw if turn == chess.WHITE else lb).append(1 if played_engine else 0)

    # expand per-side lists into full-ply arrays, matching the contract used by
    # data_generator.py and inject_cheat.py
    n = len(board.move_stack)
    aw, ab = [0] * n, [0] * n
    wi = bi = 0
    b2 = chess.Board()
    for i, mv in enumerate(board.move_stack):
        if b2.turn == chess.WHITE:
            aw[i] = lw[wi] if wi < len(lw) else 0
            wi += 1
        else:
            ab[i] = lb[bi] if bi < len(lb) else 0
            bi += 1
        b2.push(mv)
    return board, aw, ab, cheater, resigned


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--white-level', type=int, required=True)
    ap.add_argument('--black-level', type=int, default=None,
                    help='defaults to --white-level')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stockfish', default='../stockfish/stockfish.exe')
    ap.add_argument('--lc0', default='../Lc0/lc0.exe')
    ap.add_argument('--maia-dir', default='../maia_weights')
    ap.add_argument('--cheat-frac', type=float, default=0.5)
    # NOTE: there is deliberately no --rate. The engine-move fraction is an
    # OUTCOME of the trigger state machine, not an input: the cheater consults
    # when in trouble and stops once winning, so the rate varies by game exactly
    # as real assistance would. Forcing a fixed rate would make the label
    # partly a function of the sampler rather than of the position.
    ap.add_argument('--depth-min', type=int, default=12)
    ap.add_argument('--depth-max', type=int, default=22)
    ap.add_argument('--topk', type=int, default=3)
    ap.add_argument('--topk-decay', type=float, default=0.45)
    ap.add_argument('--max-loss-cp', type=int, default=30)
    # Trigger thresholds ported from data_generator.py, which were tuned by
    # hand and fire far more evenly than the gap heuristic they replace (that
    # one produced 5%, 32% and 6% engine-move rates against a 20% target).
    ap.add_argument('--worse-by-wdl', type=float, default=0.10,
                    help='consult when expected score falls to 0.5 - this')
    ap.add_argument('--sharp-thresh', type=float, default=0.35,
                    help='consult when position sharpness reaches this')
    ap.add_argument('--entropy-bits', type=float, default=1.0,
                    help='outcome entropy (max 1.585) marking a critical moment')
    ap.add_argument('--critical-prob', type=float, default=0.5,
                    help='chance of consulting at a critical moment')
    ap.add_argument('--advantage-cp', type=int, default=180,
                    help='stop consulting once winning by at least this')
    ap.add_argument('--force-after-ply', type=int, default=16,
                    help='guarantee at least one consultation from this ply on')
    ap.add_argument('--min-inject-ply', type=int, default=16)
    ap.add_argument('--resign-q', type=float, default=-0.945,
                    help='centre of the per-game resignation threshold')
    ap.add_argument('--resign-q-spread', type=float, default=0.035,
                    help='half-width of the per-game threshold range; players '
                         'differ in when they resign and a single value gives '
                         'an unnaturally narrow length distribution')
    ap.add_argument('--resign-plies', type=int, default=4,
                    help='consecutive own-moves below threshold before resigning')
    ap.add_argument('--min-plies', type=int, default=40)
    ap.add_argument('--max-plies', type=int, default=140,
                    help='hard stop; games reaching it are DISCARDED, not truncated')
    ap.add_argument('--keep-max-plies', type=int, default=110,
                    help='only keep games that finished within this many plies')
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--hash', type=int, default=256)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    b_level = args.black_level or args.white_level
    here = os.path.dirname(os.path.abspath(__file__))
    rel = lambda p: p if os.path.isabs(p) else os.path.join(here, p)
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    lbl_path = os.path.splitext(args.out)[0] + '_labels.jsonl'
    done_n = _count_lines(lbl_path)
    if done_n:
        _trim_pgn(args.out, done_n)
        print(f'  resuming: {done_n} games already simulated')
    mode = 'a' if done_n else 'w'

    print(f'[simulate_hybrid] maia-{args.white_level} vs maia-{b_level} @ nodes=1, '
          f'cheat_frac={args.cheat_frac} depth={args.depth_min}-{args.depth_max} trigger=worse/sharp/critical+state-machine')
    ladder = MaiaLadder(rel(args.lc0), rel(args.maia_dir),
                        levels=sorted({args.white_level, b_level}))
    sf = chess.engine.SimpleEngine.popen_uci(rel(args.stockfish))
    sf.configure({'Threads': args.threads, 'Hash': args.hash})

    kept = done_n
    n_cheat_games = 0
    t0 = time.time()
    try:
        with open(args.out, mode, encoding='utf-8') as fp, \
             open(lbl_path, mode, encoding='utf-8') as fl:
            attempts = 0
            while kept < args.n and attempts < args.n * 8:
                attempts += 1
                cheat = rng.random() < args.cheat_frac
                board, aw, ab, cheater, resigned = play_game(
                    ladder, sf, args, rng, args.white_level, b_level, cheat)
                if len(board.move_stack) < args.min_plies:
                    continue
                # see generate_games.py: a game at the cap was truncated, not
                # finished, and keeping it spikes the length distribution at
                # exactly the cap in a way no real game does
                if resigned is None and len(board.move_stack) >= args.max_plies \
                        and not board.is_game_over(claim_draw=True):
                    continue
                if len(board.move_stack) > args.keep_max_plies:
                    continue
                if cheat and sum(aw) + sum(ab) == 0:
                    continue  # nothing was actually consulted; not a cheat game

                game = chess.pgn.Game()
                side = ('none' if cheater is None
                        else ('white' if cheater == chess.WHITE else 'black'))
                game.headers['Event'] = (
                    f'Hybrid maia-{args.white_level} vs maia-{b_level} '
                    f'({"cheat:" + side if cheat else "clean"})')
                game.headers['Site'] = f'hyb-{args.white_level}-{b_level}-{kept}'
                game.headers['White'] = f'maia_{args.white_level}_W'
                game.headers['Black'] = f'maia_{b_level}_B'
                game.headers['WhiteElo'] = str(args.white_level)
                game.headers['BlackElo'] = str(b_level)
                game.headers['TimeControl'] = '-'
                if resigned is not None:
                    game.headers['Result'] = ('0-1' if resigned == chess.WHITE
                                              else '1-0')
                else:
                    game.headers['Result'] = board.result(claim_draw=True)
                game.headers['Termination'] = 'Normal'
                node = game
                for mv in board.move_stack:
                    node = node.add_variation(mv)
                print(game, file=fp, end='\n\n')

                fl.write(json.dumps({
                    'game_id': kept, 'site': game.headers['Site'],
                    'white_elo': args.white_level, 'black_elo': b_level,
                    'time_control': '-', 'result': game.headers['Result'],
                    'moves_count': len(board.move_stack),
                    'cheater_side': side,
                    'phase': 'cheat' if cheat else 'clean',
                    'source': 'hybrid',
                    'white_labels': aw, 'black_labels': ab,
                    # the cheat move really was played, so there is no
                    # counterfactual: score exactly what happened
                    'eval_uci': [m.uci() for m in board.move_stack],
                    'cheat_moves_white': sum(aw), 'cheat_moves_black': sum(ab),
                }) + '\n')
                fp.flush()
                fl.flush()
                kept += 1
                n_cheat_games += 1 if cheat else 0
                if kept % 10 == 0:
                    el = time.time() - t0
                    print(f'    {kept}/{args.n}  cheat={n_cheat_games}  '
                          f'[{el:.0f}s, {el/max(kept-done_n,1):.1f}s/game]')
    finally:
        sf.quit()
        ladder.close()

    print(f'\n  simulated {kept} games -> {args.out}')
    print(f'  labels: {lbl_path}')


if __name__ == '__main__':
    main()
