#!/usr/bin/env python3
"""
dose_eval.py — reviewer request 5: the dose-response curve.

How much assistance is needed before human-likeness features provide a
meaningful advantage? Five assistance rates (5%, 10%, 20%, 35%, 50% of the
cheating side's plies) on 200 real games each from the 2000-2200 band, with the
ENGINE POLICY HELD FIXED at the corpus default (top-3, 30 cp cap, depth 12-22)
so that intensity is the only thing varying.

Reported per rate:
  * Stockfish-only AUC and clean-stack AUC, with player-clustered CIs
  * the paired clean-minus-Stockfish difference, which is the quantity the
    reviewer's question is about
  * detection at a 1% false-positive budget, the operational view

The clustering unit is the (game, side): this subset carries no per-player
metadata, so each game-side is its own cluster. That is conservative — it
cannot merge correlated observations that belong together.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from ablation import tpr_at_fpr  # noqa: E402
from final_q1q3 import auc_of, move_scores  # noqa: E402
from selieri_data import FEATURE_GROUPS, grouped_split  # noqa: E402
from train_eval import train  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, '..', 'study_data')
RATES = [('005', 0.05), ('010', 0.10), ('020', 0.20),
         ('035', 0.35), ('050', 0.50)]
STACKS = ['sf', 'clean']


def load_level(tag, group):
    path = os.path.join(DD, 'dose_%s_v2_features.jsonl' % tag)
    if not os.path.isfile(path):
        return None
    cols = FEATURE_GROUPS[group]
    out = {k: [] for k in ('X', 'y_move', 'y_game', 'group', 'band', 'source',
                           'shard', 'side', 'elo', 'site', 'game_id')}
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        n = r.get('moves_count') or 0
        sides = r.get('Side') or []
        if not n or len(sides) != n:
            continue
        missing = [c for c in cols if c not in r]
        if missing:
            raise SystemExit('dose_%s missing %s' % (tag, missing[:3]))
        M = np.nan_to_num(np.array(
            [[float(r[c][i]) if r[c][i] is not None else 0.0 for c in cols]
             for i in range(n)], dtype=np.float32))
        wl = r.get('white_labels') or [0] * n
        bl = r.get('black_labels') or [0] * n
        for side, tg in ((0, 'W'), (1, 'B')):
            sel = [i for i in range(n) if sides[i] == tg]
            if len(sel) < 10:
                continue
            lab = np.array([(wl[i] if tg == 'W' else bl[i]) for i in sel],
                           dtype=np.float32)
            out['X'].append(M[sel])
            out['y_move'].append(lab)
            out['y_game'].append(float(lab.max() > 0))
            out['group'].append('g:%s:%s' % (r.get('site', ''), tg))
            out['band'].append('2000-2200')
            out['source'].append('dose_' + tag)
            out['shard'].append('dose_' + tag)
            out['side'].append(tg)
            out['elo'].append(r.get('white_elo' if tg == 'W' else 'black_elo'))
            out['site'].append(r.get('site', ''))
            out['game_id'].append(r.get('game_id'))
    for k in out:
        if k not in ('X', 'y_move'):
            out[k] = np.array(out[k],
                              dtype=object if k != 'y_game' else np.float32)
    out['cols'] = cols
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--reps', type=int, default=1000)
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--out', default='../study_data/FINAL_dose_response.json')
    args = ap.parse_args()

    res = {'design': 'engine policy fixed (top-3, 30cp, depth 12-22); only the '
                     'assistance rate varies',
           'band': '2000-2200', 'games_per_level': 200,
           'clustering': '(game, side)', 'levels': {}}

    print('  %-6s %8s %8s %8s   %-26s %-26s %-28s'
          % ('rate', 'examples', 'plies', 'injected', 'sf AUC', 'clean AUC',
             'clean - sf [95% CI]'))
    print('  ' + '-' * 120)

    for tag, rate in RATES:
        data = {st: load_level(tag, st) for st in STACKS}
        if data['sf'] is None:
            print('  %-6.2f MISSING' % rate)
            continue
        base = data['sf']
        sp = grouped_split(base['group'], seed=args.split_seed,
                           stratify=base['y_game'])
        inj = int(sum(y.sum() for y in base['y_move']))
        tot = int(sum(len(y) for y in base['y_move']))
        row = {'rate': rate, 'n_examples': len(base['X']), 'n_moves': tot,
               'n_injected': inj, 'injected_frac': inj / max(tot, 1)}

        frames = {}
        for st in STACKS:
            fs = []
            for s in range(args.seeds):
                m, sc = train(data[st], sp['train'], sp['val'], mode='move',
                              epochs=args.epochs, seed=s)
                fs.append(move_scores(m, data[st], sp['test'], sc))
            f = fs[0]
            f['score'] = np.mean([x['score'] for x in fs], axis=0)
            frames[st] = f
            lab, clus = f['label'], f['player']

            def fn(i, s=f['score'], y=lab):
                return auc_of(y[i], s[i])
            v, info = C.bootstrap(fn, clus, reps=args.reps, seed=101)
            blk = C.summarise(fn(np.arange(len(lab))), v, info, st, null=0.5)
            blk['tpr_at_fpr1'] = float(tpr_at_fpr(lab, f['score'], 0.01))
            row[st] = blk

        lab, clus = frames['sf']['label'], frames['sf']['player']
        a, b = frames['clean']['score'], frames['sf']['score']
        pt = auc_of(lab, a) - auc_of(lab, b)
        v, info = C.paired_delta(lambda i: auc_of(lab[i], a[i]),
                                 lambda i: auc_of(lab[i], b[i]),
                                 clus, reps=args.reps, seed=102)
        row['clean_minus_sf'] = C.summarise(pt, v, info, 'clean - sf')
        row['tpr_gain_at_fpr1'] = (row['clean']['tpr_at_fpr1']
                                   - row['sf']['tpr_at_fpr1'])
        res['levels'][tag] = row

        print('  %-6.2f %8d %8d %8d   %-26s %-26s %-28s'
              % (rate, row['n_examples'], tot, inj,
                 '%.4f [%.3f,%.3f]' % (row['sf']['point'],
                                       row['sf']['ci_lo'], row['sf']['ci_hi']),
                 '%.4f [%.3f,%.3f]' % (row['clean']['point'],
                                       row['clean']['ci_lo'],
                                       row['clean']['ci_hi']),
                 C.fmt(row['clean_minus_sf'])), flush=True)

        with open(args.out if os.path.isabs(args.out)
                  else os.path.join(HERE, args.out), 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2, default=float)

    print('\n  --- detection at a 1% false-positive budget\n')
    print('  %-6s %10s %10s %10s' % ('rate', 'sf', 'clean', 'gain'))
    for tag, rate in RATES:
        r = res['levels'].get(tag)
        if not r:
            continue
        print('  %-6.2f %10.4f %10.4f %+10.4f'
              % (rate, r['sf']['tpr_at_fpr1'], r['clean']['tpr_at_fpr1'],
                 r['tpr_gain_at_fpr1']))

    # Is the advantage rate-dependent? Fit a slope of the paired delta against
    # assistance rate. Reported descriptively — five points cannot support a
    # strong functional claim.
    xs = [r['rate'] for r in res['levels'].values()]
    ys = [r['clean_minus_sf']['point'] for r in res['levels'].values()]
    if len(xs) >= 3:
        sl = float(np.polyfit(xs, ys, 1)[0])
        res['delta_vs_rate_slope'] = sl
        print('\n  slope of (clean - sf) against assistance rate: %+.4f '
              'AUC per unit rate' % sl)
        print('  (descriptive only; five levels cannot support a functional '
              'claim)')

    print('\n  wrote %s' % args.out)


if __name__ == '__main__':
    main()
