#!/usr/bin/env python3
"""
sensitivity_eval.py — is the move-level result robust to how cheating is
simulated?

Reads the three re-injected regimes (sparse / moderate / strong) built on the
SAME real games from one band, and asks whether the Q1 conclusion — that the
clean stack detects assistance, and how much human-likeness adds over Stockfish
alone — holds across them.

Two evaluations per regime:

  WITHIN   train and test inside the regime. Answers "is this regime
           detectable at all", which mostly tracks how blatant it is.
  CROSS    train on the corpus default (moderate) and test on the others.
           This is the one that matters: a detector tuned to one cheating
           recipe that collapses on another is measuring the recipe.

Regimes were fixed in advance and not tuned to the outcome.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import auc_of, move_scores, slice_cols  # noqa: E402
from selieri_data import FEATURE_GROUPS, grouped_split  # noqa: E402
from train_eval import train  # noqa: E402

REGIMES = ['sparse', 'moderate', 'strong']
STACKS = ['sf', 'clean']


def load_regime(dd, name, cols_group):
    """Build an example dict from one regime's merged feature file."""
    import numpy as np
    path = os.path.join(dd, f'sens_{name}_v2_features.jsonl')
    if not os.path.isfile(path):
        return None
    cols = FEATURE_GROUPS[cols_group]
    out = {k: [] for k in ('X', 'y_move', 'y_game', 'group', 'band',
                           'source', 'shard', 'side', 'elo', 'site',
                           'game_id')}
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        n = r.get('moves_count') or 0
        sides = r.get('Side') or []
        if not n or len(sides) != n:
            continue
        missing = [c for c in cols if c not in r]
        if missing:
            raise SystemExit(f'{name}: missing {missing[:3]}')
        mat = np.array([[float(r[c][i]) if r[c][i] is not None else 0.0
                         for c in cols] for i in range(n)], dtype=np.float32)
        mat = np.nan_to_num(mat)
        wl = r.get('white_labels') or [0] * n
        bl = r.get('black_labels') or [0] * n
        for side, tag in ((0, 'W'), (1, 'B')):
            sel = [i for i in range(n) if sides[i] == tag]
            if len(sel) < 10:
                continue
            lab = np.array([(wl[i] if tag == 'W' else bl[i]) for i in sel],
                           dtype=np.float32)
            out['X'].append(mat[sel])
            out['y_move'].append(lab)
            out['y_game'].append(float(lab.max() > 0))
            # no per-player metadata in this subset, so each (game, side) is
            # its own cluster: conservative, since it cannot merge correlated
            # observations that belong together
            out['group'].append('g:%s:%s' % (r.get('site', ''), tag))
            out['band'].append('2000-2200')
            out['source'].append('sens_' + name)
            out['shard'].append('sens_' + name)
            out['side'].append(tag)
            out['elo'].append(r.get('white_elo' if tag == 'W' else 'black_elo'))
            out['site'].append(r.get('site', ''))
            out['game_id'].append(r.get('game_id'))
    for k in out:
        if k not in ('X', 'y_move'):
            out[k] = np.array(out[k], dtype=object if k != 'y_game'
                              else np.float32)
    out['cols'] = cols
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--reps', type=int, default=1000)
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--out', default='../study_data/FINAL_sensitivity.json')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    res = {'regimes': {}, 'within': {}, 'cross_from_moderate': {}}
    data = {}
    for st in STACKS:
        data[st] = {}
        for rg in REGIMES:
            data[st][rg] = load_regime(dd, rg, st)

    for rg in REGIMES:
        dset = data[STACKS[0]].get(rg)
        if dset is None:
            print('  %-9s MISSING' % rg)
            continue
        inj = int(sum(y.sum() for y in dset['y_move']))
        tot = int(sum(len(y) for y in dset['y_move']))
        res['regimes'][rg] = {'n_examples': len(dset['X']), 'n_moves': tot,
                              'n_injected': inj,
                              'injected_frac': inj / max(tot, 1)}
        print('  %-9s %4d examples, %6d plies, %5d injected (%.1f%%)'
              % (rg, len(dset['X']), tot, inj, 100 * inj / max(tot, 1)),
              flush=True)

    splits = {rg: (grouped_split(data[STACKS[0]][rg]['group'],
                                 seed=args.split_seed,
                                 stratify=data[STACKS[0]][rg]['y_game'])
                   if data[STACKS[0]].get(rg) else None)
              for rg in REGIMES}

    models = {}
    print('\n### WITHIN regime (train and test on the same recipe)\n', flush=True)
    for st in STACKS:
        for rg in REGIMES:
            dset = data[st].get(rg)
            if dset is None:
                continue
            sp = splits[rg]
            frames, mdls = [], []
            for s in range(args.seeds):
                m, sc = train(dset, sp['train'], sp['val'], mode='move',
                              epochs=args.epochs, seed=s)
                mdls.append((m, sc))
                frames.append(move_scores(m, dset, sp['test'], sc))
            models[(st, rg)] = mdls
            score = np.mean([f['score'] for f in frames], axis=0)
            lab, clus = frames[0]['label'], frames[0]['player']

            def fn(i):
                return auc_of(lab[i], score[i])
            v, info = C.bootstrap(fn, clus, reps=args.reps, seed=61)
            s_ = C.summarise(fn(np.arange(len(lab))), v, info, f'{st}@{rg}')
            res['within'].setdefault(rg, {})[st] = s_
            print('  %-9s %-6s %s' % (rg, st, C.fmt(s_)), flush=True)

    print('\n### CROSS regime (train on moderate, test on the others)\n',
          flush=True)
    for st in STACKS:
        if (st, 'moderate') not in models:
            continue
        for rg in REGIMES:
            dset = data[st].get(rg)
            if dset is None or rg == 'moderate':
                continue
            sp = splits[rg]
            frames = [move_scores(m, dset, sp['test'], sc)
                      for m, sc in models[(st, 'moderate')]]
            score = np.mean([f['score'] for f in frames], axis=0)
            lab, clus = frames[0]['label'], frames[0]['player']

            def fn(i):
                return auc_of(lab[i], score[i])
            v, info = C.bootstrap(fn, clus, reps=args.reps, seed=62)
            s_ = C.summarise(fn(np.arange(len(lab))), v, info,
                             f'{st}: moderate->{rg}')
            res['cross_from_moderate'].setdefault(rg, {})[st] = s_
            print('  moderate -> %-8s %-6s %s' % (rg, st, C.fmt(s_)),
                  flush=True)

    print('\n### does human-likeness still add over Stockfish in every regime?\n')
    for rg in REGIMES:
        a = res['within'].get(rg, {}).get('clean')
        b = res['within'].get(rg, {}).get('sf')
        if a and b:
            print('  %-9s clean %.4f vs sf %.4f  delta %+.4f'
                  % (rg, a['point'], b['point'], a['point'] - b['point']))

    with open(args.out if os.path.isabs(args.out)
              else os.path.join(here, args.out), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print('\n  wrote %s' % args.out)


if __name__ == '__main__':
    main()
