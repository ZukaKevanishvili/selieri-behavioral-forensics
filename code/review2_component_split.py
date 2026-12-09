#!/usr/bin/env python3
"""
review2_component_split.py — reviewer request R3.6 (CMC round 2).

The frozen split is grouped by player account, so no player crosses
partitions, but the two sides of one game belong to two different players and
can land in different partitions (split audit: 478 of 1,012 games). This
re-runs the principal Q1 comparison on a split grouped by connected component
of the player-game graph: a player and every opponent they met (and so on
transitively) share one partition, so no player, no game and no game
trajectory crosses partitions. Inference clusters by component.

Outputs to ../study_data/review2/R2_component_split.json. Frozen results are
untouched.
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import auc_of, move_scores, real_subset, slice_cols  # noqa: E402
from review2_q1 import rates, thr_at_fpr  # noqa: E402
from selieri_data import grouped_split, load_examples  # noqa: E402
from train_eval import train  # noqa: E402

STACKS = ['sf', 'sf+maia2', 'sf+maia3']


def components(groups, sites):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    by_site = {}
    for g, s in zip(groups, sites):
        find(g)
        by_site.setdefault(s, []).append(g)
    for gs in by_site.values():
        for g in gs[1:]:
            union(gs[0], g)
    return np.array(['comp:' + find(g) for g in groups], dtype=object)


def main():
    reps = 2000
    here = os.path.dirname(os.path.abspath(__file__))
    dd = os.path.join(here, '..', 'study_data')
    od = os.path.join(dd, 'review2')
    t0 = time.time()
    d = real_subset(load_examples(dd, 'all', verbose=False, suffix='_v2'))
    comp = components(d['group'], d['site'])
    sizes = np.array(sorted(
        [int((comp == c).sum()) for c in set(comp)], reverse=True))
    print('components: %d, largest %s game sides' % (len(sizes), sizes[:5]),
          flush=True)
    d['group_player'] = d['group']
    d['group'] = comp
    idx = grouped_split(comp, seed=42, stratify=d['y_game'])
    parts = {}
    for p in ('train', 'val', 'test'):
        parts[p] = {'n': int(len(idx[p])),
                    'pos': int(d['y_game'][idx[p]].sum()),
                    'components': len(set(comp[idx[p]]))}
    # hard checks: nothing crosses partitions
    for key in ('group_player', 'site'):
        seen = {}
        for p in ('train', 'val', 'test'):
            for i in idx[p]:
                seen.setdefault(d[key][i], set()).add(p)
        crossing = sum(1 for v in seen.values() if len(v) > 1)
        assert crossing == 0, f'{key}: {crossing} cross partitions'
        parts[f'{key}_crossing'] = crossing
    print(json.dumps(parts), flush=True)

    frames, vframes = {}, {}
    for st in STACKS:
        ds = slice_cols(d, st)
        ts, vs = [], []
        for s in range(3):
            m, sc = train(ds, idx['train'], idx['val'], mode='move',
                          epochs=20, seed=s)
            ts.append(move_scores(m, ds, idx['test'], sc))
            vs.append(move_scores(m, ds, idx['val'], sc))
            print('  %-9s seed %d  [%.0fs]' % (st, s, time.time() - t0),
                  flush=True)
        for frs, store in ((ts, frames), (vs, vframes)):
            b = dict(frs[0])
            b['score'] = np.mean([f['score'] for f in frs], axis=0)
            store[st] = b

    y = frames['sf']['label']
    clus = frames['sf']['player']        # = component id here
    res = {'components': {'n': int(len(sizes)),
                          'largest': sizes[:5].tolist(),
                          'median': float(np.median(sizes))},
           'partitions': parts,
           'test_plies': int(len(y)), 'test_injected': int(y.sum()),
           'auc': {}, 'delta': {}, 'tpr_at_val_fixed_1pct': {}}
    for st in STACKS:
        f = lambda ix, s=frames[st]['score']: auc_of(y[ix], s[ix])
        v, info = C.bootstrap(f, clus, reps=reps, seed=1)
        res['auc'][st] = C.summarise(f(np.arange(len(y))), v, info, st)
        thr = thr_at_fpr(vframes[st]['label'], vframes[st]['score'], 0.01)
        res['tpr_at_val_fixed_1pct'][st] = rates(y, frames[st]['score'], thr)
        res['tpr_at_val_fixed_1pct'][st]['threshold'] = thr
    for st in ('sf+maia2', 'sf+maia3'):
        sa, sb = frames[st]['score'], frames['sf']['score']
        point = auc_of(y, sa) - auc_of(y, sb)
        v, info = C.paired_delta(lambda ix: auc_of(y[ix], sa[ix]),
                                 lambda ix: auc_of(y[ix], sb[ix]),
                                 clus, reps=reps, seed=2)
        res['delta'][st] = C.summarise(point, v, info, f'{st} - sf')
        print('  %s' % C.fmt(res['delta'][st]), flush=True)
    for st in STACKS:
        print('  %-9s AUC %s  TPR@val-fixed-1%%FPR %.4f (test FPR %.4f)'
              % (st, C.fmt(res['auc'][st]),
                 res['tpr_at_val_fixed_1pct'][st]['tpr'],
                 res['tpr_at_val_fixed_1pct'][st]['fpr']), flush=True)
    with open(os.path.join(od, 'R2_component_split.json'), 'w') as f:
        json.dump(res, f, indent=2, default=float)
    print('done %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
