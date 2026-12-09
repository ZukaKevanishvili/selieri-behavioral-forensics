#!/usr/bin/env python3
"""
inject_leela.py — reviewer request R3.14 (CMC round 2): does the principal
result persist under an independently specified assistance policy from a
different engine family?

Policy, specified independently of the corpus injector and of the evaluator:
  engine     Leela Chess Zero v0.31.2 (CPU), network t1-256x10-distilled-swa-2432500
             (MCTS + neural policy/value; no Stockfish involvement anywhere)
  search     400 nodes per decision, MultiPV 2
  choice     Leela's own top move, deterministic (no top-k sampling, no
             centipawn cap relative to Stockfish)
  timing     same criticality rule as the corpus injector but computed from
             Leela's own evaluation: positions Leela scores beyond 400 cp count
             as decided; 20% of the cheating side's plies; no injection before
             ply 16

Games: every real game that has at least one game side in the frozen Q1 TEST
fold (q1_test_sides.json from review2_q1.py). Half the games (seed 2026) get a
cheating side, always chosen among that game's test-fold sides, so the frozen-
split models can be scored on unseen players only. Output format is identical
to inject_cheat.py, written to ../study_data/review2/ (outside every frozen
glob).

  python inject_leela.py --part 0 --nparts 2
"""

import argparse
import glob
import json
import os
import random
import sys

import chess
import chess.engine
import chess.pgn

HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.join(HERE, '..', 'study_data')
OD = os.path.join(SD, 'review2')
LC0 = os.path.join(HERE, '..', 'Lc0', 'lc0.exe')
NET = os.path.join(HERE, '..', 'Lc0', 'nets',
                   't1-256x10-distilled-swa-2432500.pb.gz')


def cp_of(info, side):
    try:
        sc = info['score'].pov(side)
    except Exception:
        return None
    if sc.is_mate():
        return 2000 if (sc.mate() or 0) > 0 else -2000
    return sc.score()


def source_games(sites):
    """site -> chess.pgn.Game from the untouched real-arm PGNs."""
    out = {}
    for pgn in sorted(glob.glob(os.path.join(SD, 'real_*_inj_games.pgn'))):
        with open(pgn, encoding='utf-8') as f:
            while True:
                g = chess.pgn.read_game(f)
                if g is None:
                    break
                s = g.headers.get('Site', '')
                if s in sites and s not in out:
                    out[s] = g
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--nodes', type=int, default=400)
    ap.add_argument('--rate', type=float, default=0.20)
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()

    sides = json.load(open(os.path.join(OD, 'q1_test_sides.json')))
    by_site = {}
    for site, side in sides:
        by_site.setdefault(site, set()).add(side)
    sites = sorted(by_site)
    games = source_games(set(sites))
    missing = [s for s in sites if s not in games]
    if missing:
        sys.exit(f'{len(missing)} test-fold games missing from source PGNs')

    # decide cheat/clean and cheater side for ALL games first, so the design
    # does not depend on how the work is partitioned
    rng = random.Random(2026)
    plan = {}
    for s in sites:
        cheat = rng.random() < 0.5
        cside = rng.choice(sorted(by_site[s])) if cheat else None
        plan[s] = (cheat, cside)
    mine = sites[args.part::args.nparts]

    pre = os.path.join(OD, f'leela_p{args.part}')
    out_pgn, out_lbl = pre + '_games.pgn', pre + '_labels.jsonl'
    done = set()
    if os.path.isfile(out_lbl):
        done = {json.loads(l)['site'] for l in open(out_lbl, encoding='utf-8')}
    n_done = len(done)

    eng = chess.engine.SimpleEngine.popen_uci(
        [LC0, f'--weights={NET}', f'--threads={args.threads}'],
        stderr=open(os.devnull, 'w'))
    with open(out_pgn, 'a', encoding='utf-8') as fp, \
         open(out_lbl, 'a', encoding='utf-8') as fl:
        for s in mine:
            if s in done:
                continue
            g = games[s]
            moves = list(g.mainline_moves())
            n = len(moves)
            eval_uci = [m.uci() for m in moves]
            lw, lb = [0] * n, [0] * n
            cheat, cside = plan[s]
            k_inj = 0
            if cheat:
                color = chess.WHITE if cside == 'W' else chess.BLACK
                board = g.board()
                cands = []
                for i, mv in enumerate(moves):
                    if board.turn == color and i >= 16:
                        info = eng.analyse(board, chess.engine.Limit(nodes=args.nodes),
                                           multipv=2)
                        heads = [(x.get('pv', [None])[0], cp_of(x, color))
                                 for x in info]
                        heads = [(m_, c_) for m_, c_ in heads
                                 if m_ is not None and c_ is not None]
                        if heads:
                            best = heads[0][1]
                            second = heads[1][1] if len(heads) > 1 else None
                            decided = abs(best) >= 400
                            gap = (best - second) if second is not None else 0
                            crit = (0 if decided else 1) * \
                                (1.0 + min(abs(gap), 300) / 300.0)
                            pick = heads[0][0]
                            if pick != mv:
                                cands.append((crit, i, pick.uci()))
                    board.push(mv)
                n_side = sum(1 for i in range(n)
                             if (i % 2 == 0) == (color == chess.WHITE))
                k = max(1, int(round(n_side * args.rate)))
                cands.sort(key=lambda t: (-t[0], t[1]))
                for _c, i, uci in sorted(cands[:k], key=lambda t: t[1]):
                    eval_uci[i] = uci
                    (lw if color == chess.WHITE else lb)[i] = 1
                    k_inj += 1
            print(g, file=fp, end='\n\n')
            fl.write(json.dumps({
                'game_id': n_done,
                'site': s,
                'white_elo': g.headers.get('WhiteElo', '?'),
                'black_elo': g.headers.get('BlackElo', '?'),
                'time_control': g.headers.get('TimeControl', ''),
                'result': g.headers.get('Result', ''),
                'moves_count': n,
                'cheater_side': ({'W': 'white', 'B': 'black'}[cside]
                                 if cheat else 'none'),
                'phase': 'cheat' if cheat else 'clean',
                'policy': f'leela-t1-256x10 nodes={args.nodes} top1',
                'white_labels': lw, 'black_labels': lb,
                'eval_uci': eval_uci,
                'cheat_moves_white': sum(lw), 'cheat_moves_black': sum(lb),
            }) + '\n')
            fp.flush()
            fl.flush()
            n_done += 1
            print(f'  {n_done}/{len(mine)} {s} cheat={cheat} injected={k_inj}',
                  flush=True)
    eng.quit()


if __name__ == '__main__':
    main()
