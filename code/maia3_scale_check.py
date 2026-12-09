#!/usr/bin/env python3
"""
maia3_scale_check.py — does a larger Maia-3 change the human-likeness channel?

Robustness / future-scaling only, not primary science. The whole corpus was
extracted with `maia3-5m`; re-extracting it with `maia3-23m` would cost another
full day. This asks the cheaper prior question on a representative high-Elo
subset: do the two models actually disagree enough to matter?

If their policies agree closely on the positions where the channel does its
work, re-extraction buys nothing and should not be run. If they diverge
substantially, that is a concrete reason to spend the compute.

Measured on real 2200-2600 positions, which is where the study most needs the
human model to be informative and where Maia-1 and Maia-2 cannot go at all:

  * total-variation distance between the two policies, per position
  * agreement on the top move
  * probability assigned to the ACTUAL played move (the quantity the features
    are built from) and its correlation between models
"""

import argparse
import os
import sys

import chess
import chess.pgn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROBES = [1900, 2100, 2300, 2500]


def build(model):
    from extract_features import Maia3Ladder
    return Maia3Ladder(model=model, probes=PROBES)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pgn', default='../study_data/real_2300_2500.pgn')
    ap.add_argument('--positions', type=int, default=120)
    ap.add_argument('--every', type=int, default=8,
                    help='sample every Nth ply after the opening')
    ap.add_argument('--small', default='maia3-5m')
    ap.add_argument('--large', default='maia3-23m')
    ap.add_argument('--out', default='../study_data/FINAL_maia3_scale.json')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    pgn = args.pgn if os.path.isabs(args.pgn) else os.path.join(here, args.pgn)

    boards, played = [], []
    with open(pgn, encoding='utf-8') as f:
        while len(boards) < args.positions:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            b = g.board()
            for i, mv in enumerate(g.mainline_moves()):
                if i >= 16 and i % args.every == 0 and len(boards) < args.positions:
                    boards.append(b.copy())
                    played.append(mv.uci())
                b.push(mv)
    print('  %d real 2200-2600 positions' % len(boards), flush=True)

    print('  loading %s ...' % args.small, flush=True)
    small = build(args.small)
    print('  loading %s ...' % args.large, flush=True)
    large = build(args.large)

    tvs, same_top, p_small, p_large = [], [], [], []
    for b, uci in zip(boards, played):
        ps = small.policy(b)
        pl = large.policy(b)
        for r in PROBES:
            a, c = ps.get(r, {}), pl.get(r, {})
            keys = set(a) | set(c)
            if not keys:
                continue
            tvs.append(0.5 * sum(abs(a.get(k, 0.0) - c.get(k, 0.0))
                                 for k in keys))
            same_top.append(1.0 if (a and c and max(a, key=a.get)
                                    == max(c, key=c.get)) else 0.0)
            p_small.append(a.get(uci, 0.0))
            p_large.append(c.get(uci, 0.0))

    tvs = np.array(tvs)
    ps_ = np.array(p_small)
    pl_ = np.array(p_large)
    corr = float(np.corrcoef(ps_, pl_)[0, 1]) if len(ps_) > 2 else float('nan')

    res = {
        'small': args.small, 'large': args.large,
        'n_positions': len(boards), 'n_comparisons': int(len(tvs)),
        'probes': PROBES,
        'tv_mean': float(tvs.mean()), 'tv_median': float(np.median(tvs)),
        'tv_p90': float(np.percentile(tvs, 90)),
        'top_move_agreement': float(np.mean(same_top)),
        'played_move_prob_mean_small': float(ps_.mean()),
        'played_move_prob_mean_large': float(pl_.mean()),
        'played_move_prob_correlation': corr,
    }

    print()
    print('  mean TV distance between policies : %.4f' % res['tv_mean'])
    print('  median / p90                      : %.4f / %.4f'
          % (res['tv_median'], res['tv_p90']))
    print('  top-move agreement                : %.1f%%'
          % (100 * res['top_move_agreement']))
    print('  p(played move): 5M %.4f vs 23M %.4f, correlation %.4f'
          % (res['played_move_prob_mean_small'],
             res['played_move_prob_mean_large'], corr))
    print()
    # The features are built from the played move's probability, so its
    # correlation across models is the quantity that decides whether
    # re-extraction could move any result.
    if corr > 0.95 and res['tv_mean'] < 0.15:
        verdict = ('MODELS AGREE CLOSELY — re-extracting the corpus with the '
                   'larger model is not justified')
    elif corr > 0.85:
        verdict = ('MODERATE DIVERGENCE — the channel would shift somewhat; '
                   're-extraction is optional and unlikely to change '
                   'conclusions')
    else:
        verdict = ('SUBSTANTIAL DIVERGENCE — the larger model behaves '
                   'differently enough that re-extraction is worth the compute')
    res['verdict'] = verdict
    print('  VERDICT: %s' % verdict)

    import json
    with open(args.out if os.path.isabs(args.out)
              else os.path.join(here, args.out), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print('  wrote %s' % args.out)


if __name__ == '__main__':
    main()
