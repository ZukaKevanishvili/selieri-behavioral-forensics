#!/usr/bin/env python3
"""
eval_validation.py — score the detector against real sanctioned accounts.

Every other result in this study uses labels we constructed ourselves. This is
the only test against outside ground truth: 149 games in which one player's
Lichess account was later closed for a terms-of-service breach.

The design is deliberately conservative. Each game yields two (game, side)
examples, and the sanctioned account's opponent is the control — same game,
same positions, same clock, same time control, same rating band. So the test
is not "can the model tell a cheater from a random player", it is "within a
single game, does the model rank the later-banned account above the person
sitting across from them". That controls away almost everything except who was
moving.

Caveats that must travel with any number produced here:
  * tosViolation covers every ToS breach, not only engine use
  * it is per ACCOUNT, not per game: a sanctioned player's games are not all
    cheated, so the positive class is heavily diluted and any AUC here is a
    LOWER bound on real discrimination
  * the ban postdates the game by years
  * a player banned for engine use may not have used one in the sampled game

The model is trained on injected games only and never sees this set.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selieri_data import load_examples, grouped_split, FEATURE_GROUPS  # noqa: E402
from train_eval import train, predict, restrict, score_block, fpr_at_tpr  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--suffix', default='_v2',
                    help="feature-schema generation: '_v2' (with "
                         "Maia-3) or '' for the v1 files")
    ap.add_argument('--feature-set', default='all', choices=sorted(FEATURE_GROUPS))
    ap.add_argument('--train-source', default='real',
                    choices=['real', 'synthetic', 'hybrid'])
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=20)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(here, args.data_dir)

    d = load_examples(dd, args.feature_set, verbose=False, suffix=args.suffix)
    TR = restrict(d, args.train_source)
    VA = restrict(d, 'validation')
    if not VA['X']:
        raise SystemExit('validation set not extracted')

    y = VA['y_game']
    print(f'  train source : {args.train_source}  ({len(TR["X"])} examples)')
    print(f'  validation   : {len(VA["X"])} examples, '
          f'{int(y.sum())} sanctioned / {int((1 - y).sum())} opponents')
    bands = VA['band']
    print(f'  bands        : ' + '  '.join(
        f'{b}={int((bands == b).sum())}' for b in sorted(set(bands))))
    print()

    aucs, fprs, gaps = [], [], []
    for k in range(args.seeds):
        sd = 42 + 1000 * k
        idx = grouped_split(TR['group'], seed=sd, stratify=TR['y_game'])
        model, sc = train(TR, idx['train'], idx['val'], mode='move',
                          epochs=args.epochs, seed=sd)
        s, yy, _, _ = predict(model, VA, np.arange(len(VA['X'])), sc, mode='move')
        m = score_block(yy, s)
        aucs.append(m['auc'])
        fprs.append(m['fpr@90'])
        gaps.append(float(s[yy == 1].mean() - s[yy == 0].mean()))

    a, f_, g = np.array(aucs), np.array(fprs), np.array(gaps)
    print(f'  AUC (sanctioned vs their own opponent) : '
          f'{a.mean():.4f} +/- {a.std():.4f}')
    print(f'  mean score gap                         : '
          f'{g.mean():+.4f} +/- {g.std():.4f}')
    print(f'  FPR@90                                 : '
          f'{f_.mean():.4f} +/- {f_.std():.4f}')
    print()
    # a one-sample test against chance is the honest summary
    from math import sqrt, erf
    t = (a.mean() - 0.5) / (a.std(ddof=1) / sqrt(len(a))) if a.std(ddof=1) > 0 else 0.0
    p = 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))
    print(f'  vs chance (AUC=0.5): t={t:.2f}  p={p:.4f}')
    print()
    if a.mean() > 0.5 and p < 0.05:
        print('  => the detector ranks later-banned accounts above their own')
        print('     opponents better than chance, on real games it never saw.')
    else:
        print('  => no significant separation. Given the dilution described in')
        print('     the docstring this is a weak test, but it is the only')
        print('     external evidence available and a null result stands.')


if __name__ == '__main__':
    main()
