#!/usr/bin/env python3
"""
pergame_final.py — whole-game classifiers, validated against sanctioned accounts.

Trains game-level detectors on generated cheating and evaluates them on the one
piece of real-world evidence available:

  positive  a (game, side) belonging to an account Lichess later closed for
            computer assistance
  negative  the SAME GAME's opponent — same position sequence, same clock, same
            time control, and no sanction

The same-game control is what makes this worth doing. Absolute score levels
drift with opening, opponent strength and game length; pairing the two sides of
one game removes all of that, so the paired analysis is reported alongside the
pooled AUC and is the stricter of the two.

The label is WEAK and account-level. "Later closed for computer assistance"
does not identify which moves were assisted, nor guarantee that this particular
game was. Every number here is external corroboration, never ground truth.

Clustering is by ACCOUNT, not by game: one account contributes up to 8 games,
so resampling games would treat correlated observations as independent.
"""

import argparse
import collections
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import slice_cols  # noqa: E402
from selieri_data import grouped_split, load_examples  # noqa: E402
from train_eval import batches, fpr_at_tpr, train  # noqa: E402

STACK = 'clean'


def by_source(d, *srcs):
    keep = [i for i, s in enumerate(d['source']) if s in srcs]
    return {k: (v if k == 'cols' else
                ([d['X'][i] for i in keep] if k == 'X' else
                 [d['y_move'][i] for i in keep] if k == 'y_move' else
                 np.array([v[i] for i in keep])))
            for k, v in d.items()}


def account_index(dd):
    """(site, side) -> account name, from the validation PGN headers."""
    import chess.pgn
    idx = {}
    p = os.path.join(dd, 'validation_banned_games.pgn')
    with open(p, encoding='utf-8') as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            s = g.headers.get('Site', '')
            idx[(s, 'W')] = (g.headers.get('White') or '').lower()
            idx[(s, 'B')] = (g.headers.get('Black') or '').lower()
    return idx


def game_scores(model, d, idx, scaler):
    model.eval()
    sc, y, site, side = [], [], [], []
    with torch.no_grad():
        for x, lens, _ym, yy, sel in batches(d, idx, scaler, shuffle=False):
            logits, _ = model(x, lens)
            p = torch.sigmoid(logits)
            sc.extend(p.tolist())
            y.extend(yy.tolist())
            for k in sel:
                site.append(d['site'][k])
                side.append(d['side'][k])
    return (np.array(sc, dtype=float), np.array(y, dtype=float),
            np.array(site), np.array(side))


def paired_analysis(score, y, site, reps, seed=31):
    """Within-game comparison: sanctioned side vs its own opponent."""
    by = collections.defaultdict(dict)
    for s, yy, st in zip(score, y, site):
        by[st][int(yy)] = s
    pairs = [(v[1], v[0]) for v in by.values() if 0 in v and 1 in v]
    if len(pairs) < 10:
        return None
    pos = np.array([a for a, _ in pairs])
    neg = np.array([b for _, b in pairs])
    diff = pos - neg
    games = np.arange(len(pairs))

    def frac_correct(i):
        d = diff[i]
        return float((d > 0).mean() + 0.5 * (d == 0).mean())

    def mean_diff(i):
        return float(diff[i].mean())

    v1, i1 = C.bootstrap(frac_correct, games, reps=reps, seed=seed)
    v2, i2 = C.bootstrap(mean_diff, games, reps=reps, seed=seed + 1)
    return {
        'n_pairs': len(pairs),
        'frac_sanctioned_scored_higher': C.summarise(frac_correct(games),
                                                     v1, i1, 'paired_frac',
                                                     null=0.5),
        'mean_score_difference': C.summarise(mean_diff(games), v2, i2,
                                             'paired_mean_diff'),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--suffix', default='_v2')
    ap.add_argument('--stack', default=STACK)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--out', default='../study_data/FINAL_pergame.json')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    d = load_examples(dd, args.stack, verbose=False, suffix=args.suffix)
    acct = account_index(dd)
    val = by_source(d, 'validation')
    print('  stack=%s (%d cols); validation: %d examples, %d positive'
          % (args.stack, len(d['cols']), len(val['X']), int(val['y_game'].sum())),
          flush=True)

    accounts = np.array([acct.get((s, sd), f'{s}:{sd}')
                         for s, sd in zip(val['site'], val['side'])])
    print('  %d unique accounts across %d examples'
          % (len(set(accounts)), len(accounts)), flush=True)

    res = {'stack': args.stack, 'n_val': len(val['X']),
           'n_val_positive': int(val['y_game'].sum()),
           'n_val_accounts': int(len(set(accounts))),
           'label_strength': 'WEAK account-level external validation, '
                             'not per-move ground truth',
           'arms': {}}

    for arm_name, srcs in (('synthetic', ('synthetic',)),
                           ('synthetic_matched', ('synthetic_matched',)),
                           ('hybrid', ('hybrid',)),
                           ('synthetic+hybrid', ('synthetic', 'hybrid'))):
        tr = by_source(d, *srcs)
        if not tr['X']:
            continue
        ti = grouped_split(tr['group'], seed=args.split_seed,
                           stratify=tr['y_game'])
        preds = []
        for s in range(args.seeds):
            m, sc = train(slice_cols(tr, args.stack), ti['train'], ti['val'],
                          mode='game', epochs=args.epochs, seed=s)
            preds.append(game_scores(m, slice_cols(val, args.stack),
                                     np.arange(len(val['X'])), sc))
        score = np.mean([p[0] for p in preds], axis=0)
        y, site, side = preds[0][1], preds[0][2], preds[0][3]

        def auc_fn(i):
            yy = y[i]
            if yy.sum() == 0 or (1 - yy).sum() == 0:
                return float('nan')
            return float(roc_auc_score(yy, score[i]))

        v, info = C.bootstrap(auc_fn, accounts, reps=args.reps, seed=41)
        block = {
            'n_train': len(ti['train']),
            'auc': C.summarise(auc_fn(np.arange(len(y))), v, info,
                               f'{arm_name}->validation', null=0.5),
            'fpr@90': float(fpr_at_tpr(y, score, 0.90)),
            'score_mean_positive': float(score[y == 1].mean()),
            'score_mean_negative': float(score[y == 0].mean()),
            'score_sd_positive': float(score[y == 1].std()),
            'score_sd_negative': float(score[y == 0].std()),
            'paired': paired_analysis(score, y, site, args.reps),
        }
        res['arms'][arm_name] = block
        pa = block['paired']
        print('\n  %s -> sanctioned validation' % arm_name)
        print('    AUC (account-clustered) %s' % C.fmt(block['auc']))
        print('    score mean: sanctioned %.4f (sd %.4f), control %.4f (sd %.4f)'
              % (block['score_mean_positive'], block['score_sd_positive'],
                 block['score_mean_negative'], block['score_sd_negative']))
        if pa:
            print('    paired within game (n=%d): sanctioned scored higher in %s'
                  % (pa['n_pairs'],
                     C.fmt(pa['frac_sanctioned_scored_higher'], 3)))
            print('    paired mean score difference %s'
                  % C.fmt(pa['mean_score_difference'], 4))
        print('    FPR@90%%TPR = %.3f' % block['fpr@90'], flush=True)

    with open(args.out if os.path.isabs(args.out)
              else os.path.join(here, args.out), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print('\n  wrote %s' % args.out)


if __name__ == '__main__':
    main()
