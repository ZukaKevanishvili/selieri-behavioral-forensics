#!/usr/bin/env python3
"""
shortcut_example_level.py — reviewer request 4, at the aggregation the reported
collapse actually lives in.

The headline shortcut result in the frozen study is EXAMPLE-level: a (game,
side) is scored by the maximum of its per-ply scores, and synthetic->real
transfer falls 0.9023 -> 0.6698 when Maia-1 is added. The first version of the
controlled ablation measured MOVE-level AUC instead, where the same models move
only 0.9380 -> 0.9127. Both are real, but only the example-level figure is the
one the paper claims collapsed, so the causal ablation has to be run there or it
demonstrates recovery of a different quantity.

Both aggregations are reported here, from the same fitted models, so the two
can be compared directly:

  clean                    Stockfish + Maia-2 + Maia-3
  clean + maia1 (all)      plus all 35 Maia-1 columns
  clean + maia1 (clean 9)  plus ONLY the 9 columns the audit cleared,
                           i.e. the 26 implicated ones removed

If the collapse is caused by those 26 columns, the third stack should recover it.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import auc_of, move_scores, real_subset  # noqa: E402
from reviewer_experiments import (MAIA1_NONLEAKING, by_source,
                                  slice_cols)  # noqa: E402
from selieri_data import (FEATURE_GROUPS, MAIA1_LEAKING_COLS, grouped_split,
                          load_examples)  # noqa: E402
from train_eval import train  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, '..', 'study_data')
SPLIT_SEED = 42


def example_view(frame):
    """Collapse per-ply scores to one score per (game, side).

    Example boundaries are recovered from the ply counter resetting to 0, which
    is how move_scores emits them. The example score is the MAX over its plies
    and the label is 1 if any ply was injected — identical to how the frozen
    example-level transfer numbers were produced.
    """
    ply = frame['ply'].astype(int)
    starts = np.flatnonzero(ply == 0)
    ends = np.append(starts[1:], len(ply))
    sc, lab, grp = [], [], []
    for a, b in zip(starts, ends):
        sc.append(float(frame['score'][a:b].max()))
        lab.append(float(frame['label'][a:b].max() > 0))
        grp.append(str(frame['player'][a]))
    return np.array(sc), np.array(lab), np.array(grp)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--out', default='../study_data/FINAL_shortcut_causal.json')
    args = ap.parse_args()

    d = load_examples(DD, 'all', verbose=False, suffix='_v2')
    real = real_subset(d)
    idx = grouped_split(real['group'], seed=SPLIT_SEED,
                        stratify=real['y_game'])
    synth = by_source(d, 'synthetic')
    si = grouped_split(synth['group'], seed=SPLIT_SEED,
                       stratify=synth['y_game'])

    stacks = {
        'clean': FEATURE_GROUPS['clean'],
        'clean+maia1_all': FEATURE_GROUPS['clean+maia1'],
        'clean+maia1_nonleaking': FEATURE_GROUPS['clean'] + MAIA1_NONLEAKING,
    }
    print('  synthetic->real transfer, frozen split seed %d' % SPLIT_SEED)
    print('  26 implicated columns removed in the third stack; %d Maia-1 '
          'columns retained\n' % len(MAIA1_NONLEAKING))

    res = {'n_leaking_removed': len(MAIA1_LEAKING_COLS),
           'maia1_columns_retained': MAIA1_NONLEAKING,
           'aggregations': {'move_level': {}, 'example_level': {}},
           'frozen_reference': {
               'example_level_clean': 0.9023,
               'example_level_sf_maia1': 0.6849,
               'example_level_clean_maia1': 0.6698,
               'note': 'from RESULTS_clean_v2.json (rerun_clean.py), '
                       'seed-averaged, example-level'}}

    frames = {}
    for name, cols in stacks.items():
        fs = []
        for s in range(args.seeds):
            m, sc = train(slice_cols(synth, cols), si['train'], si['val'],
                          mode='move', epochs=args.epochs, seed=s)
            fs.append(move_scores(m, slice_cols(real, cols), idx['test'], sc))
        f = fs[0]
        f['score'] = np.mean([x['score'] for x in fs], axis=0)
        frames[name] = f
        print('  trained %-26s (%3d cols)' % (name, len(cols)), flush=True)

    for agg in ('move_level', 'example_level'):
        print('\n### %s\n' % agg.replace('_', ' ').upper())
        prepared = {}
        for name, f in frames.items():
            if agg == 'move_level':
                s, y, g = f['score'], f['label'], f['player']
            else:
                s, y, g = example_view(f)
            prepared[name] = (s, y, g)

            def fn(i, s=s, y=y):
                return auc_of(y[i], s[i])
            v, info = C.bootstrap(fn, g, reps=args.reps, seed=111)
            blk = C.summarise(fn(np.arange(len(y))), v, info, name, null=0.5)
            blk['n_units'] = int(len(y))
            blk['n_positive'] = int(y.sum())
            blk['n_cols'] = len(stacks[name])
            res['aggregations'][agg][name] = blk
            print('  %-26s n=%5d  AUC %s'
                  % (name, len(y), C.fmt(blk)), flush=True)

        pairs = [('clean+maia1_all - clean', 'clean+maia1_all', 'clean'),
                 ('clean+maia1_nonleaking - clean',
                  'clean+maia1_nonleaking', 'clean'),
                 ('clean+maia1_nonleaking - clean+maia1_all',
                  'clean+maia1_nonleaking', 'clean+maia1_all')]
        res['aggregations'][agg]['paired'] = {}
        print()
        for label, hi, lo in pairs:
            sa, y, g = prepared[hi]
            sb = prepared[lo][0]
            pt = auc_of(y, sa) - auc_of(y, sb)
            v, info = C.paired_delta(lambda i: auc_of(y[i], sa[i]),
                                     lambda i: auc_of(y[i], sb[i]),
                                     g, reps=args.reps, seed=112)
            blk = C.summarise(pt, v, info, label)
            res['aggregations'][agg]['paired'][label] = blk
            print('  %-46s %s' % (label, C.fmt(blk)))

        a = res['aggregations'][agg]['clean']['point']
        b = res['aggregations'][agg]['clean+maia1_all']['point']
        c = res['aggregations'][agg]['clean+maia1_nonleaking']['point']
        rec = {'collapse': b - a, 'after_removal': c - a,
               'recovered': c - b,
               'recovered_fraction': (c - b) / (a - b) if (a - b) else None}
        res['aggregations'][agg]['recovery'] = rec
        print('\n  collapse from adding all Maia-1      : %+.4f' % rec['collapse'])
        print('  recovered by removing the 26 columns : %+.4f' % rec['recovered'])
        if rec['recovered_fraction'] is not None:
            print('  fraction of the collapse recovered   : %.1f%%'
                  % (100 * rec['recovered_fraction']))
        print('  residual gap to the clean stack      : %+.4f'
              % rec['after_removal'])

    dest = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    with open(dest, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print('\n  wrote %s' % args.out)


if __name__ == '__main__':
    main()
