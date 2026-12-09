#!/usr/bin/env python3
"""
inject_cheat.py — build a matched counterfactual cheat/clean corpus from real
human games.

Design
------
Substituting a move inside a real game makes every subsequent recorded move
illegal, so the naive "replace and continue" approach forces you back into
simulated play — which is exactly the circularity this study is trying to
escape.

Instead this builds **matched counterfactual pairs**. The PGN is left completely
untouched (it still replays legally, and every position in it was produced by
two real humans). A sidecar label file records, per ply:

  eval_uci[i] : the move to be *scored* at ply i
  label[i]    : 1 if that move was substituted by the engine, else 0

For a clean game, eval_uci is exactly the move the human played. For a cheat
game, selected plies of one side carry the engine's choice instead. The board is
always advanced by the real move, so positions, opponent, clock and rating are
100% genuine and identical across the pair.

This makes the discrimination task exactly the one a detector faces — "was the
move played in this position engine-chosen or human-chosen?" — under a design
where cheat and clean differ in the move alone and in nothing else. No
divergent trajectories, no synthetic opponent, no confounds.

The cost is that a substituted move does not influence later positions the way a
real cheater's would. That is a genuine limitation and belongs in the paper; it
is a far smaller one than generating the entire clean class from the same
network used to score human-likeness.

Injection policy
----------------
Cheaters consult at moments that matter, not uniformly. Candidate plies are
scored for criticality (position not already decided, and a real choice
available) and the top fraction is injected. Plies where the engine's move
already equals the human's move are skipped — substituting there would create a
positive label with no signal and would poison the training set.

Usage
-----
  python inject_cheat.py --pgn ../study_data/clean_2200_2600.pgn \
                         --out-dir ../study_data --cheat-frac 0.5 \
                         --rate 0.20 --stockfish ../stockfish/stockfish.exe
"""

import argparse
import json
import os
import random
import sys
import time

import chess
import chess.engine
import chess.pgn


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


def analyse(engine, board, limit, multipv=2):
    try:
        return engine.analyse(board, limit, multipv=multipv)
    except Exception:
        return None


def cp_of(info, side):
    """Centipawn score from `side`'s point of view, mate mapped to +/-2000."""
    try:
        sc = info['score'].pov(side)
    except Exception:
        return None
    if sc.is_mate():
        m = sc.mate()
        return 2000 if (m or 0) > 0 else -2000
    return sc.score()


def build_game(engine, game, cheat, args, rng):
    """Return (labels_white, labels_black, eval_uci, cheater_side, n_injected)."""
    board = game.board()
    moves = list(game.mainline_moves())
    n = len(moves)
    if n < args.min_plies or n > args.max_plies:
        return None

    eval_uci = [m.uci() for m in moves]
    lw = [0] * n
    lb = [0] * n

    if not cheat:
        return lw, lb, eval_uci, 'none', 0

    cheater = rng.choice([chess.WHITE, chess.BLACK])

    # Pass 1 — score every candidate ply of the cheating side for criticality
    # and record the engine's preferred move there.
    # Engine diversity. If every injected move is the same engine's top choice at
    # one fixed depth, then "SF rank == 1" becomes a perfect label and the study
    # measures the injector rather than cheating: a smoke test at fixed depth 18
    # gave SF_D20_Rank = 1.000 on injected moves vs 2.743 on human moves.
    #
    # Real assistance is noisier: different engines, hardware, depths, and users
    # who do not follow the top line every time. Observed engine-match rates for
    # sanctioned accounts sit well below 100%. So the injection depth is jittered
    # per move and the choice is sampled from the top-k rather than always taken
    # from the head of the PV.
    cands = []
    board = game.board()
    for i, mv in enumerate(moves):
        if board.turn == cheater and i >= args.min_inject_ply:
            d = rng.randint(args.depth_min, args.depth_max) if args.depth_min else None
            limit = (chess.engine.Limit(depth=d) if d
                     else chess.engine.Limit(time=args.time))
            info = analyse(engine, board, limit, multipv=args.topk)
            if info:
                heads = [(inf.get('pv', [None])[0], cp_of(inf, cheater))
                         for inf in info]
                heads = [(m_, s_) for m_, s_ in heads if m_ is not None and s_ is not None]
                if heads:
                    s_best = heads[0][1]
                    s_second = heads[1][1] if len(heads) > 1 else None
                    decided = abs(s_best) >= args.decided_cp
                    gap = (s_best - s_second) if s_second is not None else 0
                    crit = (0 if decided else 1) * (1.0 + min(abs(gap), 300) / 300.0)

                    # sample among top-k, weighted toward the best move but not
                    # deterministic, and never more than --max-loss-cp worse
                    pool = [(m_, s_) for m_, s_ in heads
                            if s_best - s_ <= args.max_loss_cp]
                    if pool:
                        wts = [args.topk_decay ** j for j in range(len(pool))]
                        pick = rng.choices(pool, weights=wts, k=1)[0][0]
                        if pick != mv:
                            cands.append((crit, i, pick.uci()))
        board.push(mv)

    if not cands:
        return lw, lb, eval_uci, ('white' if cheater == chess.WHITE else 'black'), 0

    n_side = sum(1 for i, m in enumerate(moves)
                 if (i % 2 == 0) == (cheater == chess.WHITE))
    k = max(1, int(round(n_side * args.rate)))
    cands.sort(key=lambda t: (-t[0], t[1]))
    chosen = sorted(cands[:k], key=lambda t: t[1])

    for _crit, i, uci in chosen:
        eval_uci[i] = uci
        if cheater == chess.WHITE:
            lw[i] = 1
        else:
            lb[i] = 1

    return lw, lb, eval_uci, ('white' if cheater == chess.WHITE else 'black'), len(chosen)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pgn', required=True, help='real human games from fetch_lichess.py')
    ap.add_argument('--out-dir', default='.')
    ap.add_argument('--prefix', default='study')
    ap.add_argument('--stockfish', default='../stockfish/stockfish.exe')
    ap.add_argument('--cheat-frac', type=float, default=0.5,
                    help='fraction of games that become cheat games')
    ap.add_argument('--rate', type=float, default=0.20,
                    help='fraction of the cheater\'s moves that get substituted')
    ap.add_argument('--depth-min', type=int, default=12,
                    help='low end of the jittered injection depth (0 = use --time)')
    ap.add_argument('--depth-max', type=int, default=22,
                    help='high end of the jittered injection depth')
    ap.add_argument('--topk', type=int, default=3,
                    help='sample the injected move from this many engine heads')
    ap.add_argument('--topk-decay', type=float, default=0.45,
                    help='geometric weight decay across the top-k (1.0 = uniform)')
    ap.add_argument('--max-loss-cp', type=int, default=30,
                    help='never inject a move this much worse than the engine best')
    ap.add_argument('--time', type=float, default=0.25)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--hash', type=int, default=256)
    ap.add_argument('--min-plies', type=int, default=40)
    ap.add_argument('--max-plies', type=int, default=110,
                    help='skip games longer than this so every shard shares one\n'
                         'length distribution regardless of when it was fetched')
    ap.add_argument('--min-inject-ply', type=int, default=16,
                    help='no injection inside the opening book phase')
    ap.add_argument('--decided-cp', type=int, default=400,
                    help='|eval| above which the game counts as already decided')
    ap.add_argument('--limit', type=int, default=0, help='cap games processed (0=all)')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    out_pgn = os.path.join(args.out_dir, f'{args.prefix}_games.pgn')
    out_lbl = os.path.join(args.out_dir, f'{args.prefix}_labels.jsonl')

    sf_path = args.stockfish
    if not os.path.isabs(sf_path):
        sf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), sf_path)
    if not os.path.isfile(sf_path):
        sys.exit(f'Stockfish not found: {sf_path}')

    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    engine.configure({'Threads': args.threads, 'Hash': args.hash})

    # Resume by identity, not by position. Games already present are skipped
    # wherever they sit in the source, so removing rows from the middle of the
    # label file (split_banned.py does exactly that) cannot cause re-injection.
    done_sites, done_n = set(), 0
    if os.path.isfile(out_lbl):
        with open(out_lbl, encoding='utf-8', errors='replace') as f:
            for line in f:
                try:
                    done_sites.add(json.loads(line).get('site', ''))
                    done_n += 1
                except Exception:
                    pass
    if done_n:
        _trim_pgn(out_pgn, done_n)
        print(f'  resuming: {done_n} games already injected (skipping by site)')
    mode = 'a' if done_n else 'w'

    n_games = done_n
    n_cheat = n_inj = 0
    t0 = time.time()
    print(f'[inject_cheat] pgn={args.pgn} rate={args.rate} '
          f'depth={args.depth_min}-{args.depth_max} topk={args.topk} '
          f'decay={args.topk_decay} max_loss={args.max_loss_cp}cp '
          f'cheat_frac={args.cheat_frac}')

    try:
        with open(args.pgn, encoding='utf-8') as fin, \
             open(out_pgn, mode, encoding='utf-8') as fpgn, \
             open(out_lbl, mode, encoding='utf-8') as flbl:
            while True:
                game = chess.pgn.read_game(fin)
                if game is None:
                    break
                if args.limit and n_games >= args.limit:
                    break
                if game.headers.get('Site', '') in done_sites:
                    continue     # already injected, wherever it sits

                cheat = rng.random() < args.cheat_frac
                res = build_game(engine, game, cheat, args, rng)
                if res is None:
                    continue
                lw, lb, eval_uci, cheater_side, k = res

                gid = n_games
                game.headers['Site'] = game.headers.get('Site', '')
                print(game, file=fpgn, end='\n\n')
                flbl.write(json.dumps({
                    'game_id': gid,
                    'site': game.headers.get('Site', ''),
                    'white_elo': game.headers.get('WhiteElo', '?'),
                    'black_elo': game.headers.get('BlackElo', '?'),
                    'time_control': game.headers.get('TimeControl', ''),
                    'result': game.headers.get('Result', ''),
                    'moves_count': len(lw),
                    'cheater_side': cheater_side,
                    'phase': 'cheat' if cheat else 'clean',
                    'white_labels': lw,          # full-ply arrays, matching the
                    'black_labels': lb,          # data_generator.py contract
                    'eval_uci': eval_uci,
                    'cheat_moves_white': sum(lw),
                    'cheat_moves_black': sum(lb),
                }) + '\n')

                fpgn.flush()
                flbl.flush()
                n_games += 1
                n_cheat += 1 if cheat else 0
                n_inj += k
                if n_games % 25 == 0:
                    print(f'    {n_games} games  {n_cheat} cheat  {n_inj} injected  '
                          f'[{time.time()-t0:.0f}s]')
    finally:
        engine.quit()

    print(f'\n  games={n_games}  cheat={n_cheat}  clean={n_games-n_cheat}  '
          f'injected_moves={n_inj}')
    print(f'  PGN   : {out_pgn}')
    print(f'  labels: {out_lbl}')


if __name__ == '__main__':
    main()
