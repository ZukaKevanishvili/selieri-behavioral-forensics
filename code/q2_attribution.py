#!/usr/bin/env python3
"""
q2_attribution.py — do provenance cues and cheating cues live in the same
feature subspace?

Q2 produced an apparent paradox: matched synthetic games are almost perfectly
distinguishable from real games (AUC ~0.97), yet a detector trained on those
same synthetic games transfers to real games at ~0.90 against a ~0.97 in-domain
ceiling. High domain separability coexists with high downstream transfer.

Those are only contradictory if the same features carry both signals. If
provenance is written mostly in one feature family and assistance mostly in
another, a detector can ignore the first and still work across domains.

This tests it cheaply, with no new extraction: each feature family is trained
separately on two tasks over the same examples —

  DOMAIN  real vs matched-synthetic  (which corpus is this from?)
  CHEAT   injected vs clean, real arm only  (was this move assisted?)

and the two profiles are compared. A family that is strong on DOMAIN and weak
on CHEAT is a provenance channel; the reverse is a transferable one.
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import (assert_folds_ok, auc_of, move_scores, real_subset,
                        slice_cols)  # noqa: E402
from selieri_data import grouped_split, load_examples  # noqa: E402
from train_eval import batches, train  # noqa: E402

FAMILIES = ['sf', 'maia2', 'maia3', 'clean']


def by_source(d, *srcs):
    keep = [i for i, s in enumerate(d['source']) if s in srcs]
    return {k: (v if k == 'cols' else
                ([d['X'][i] for i in keep] if k == 'X' else
                 [d['y_move'][i] for i in keep] if k == 'y_move' else
                 np.array([v[i] for i in keep])))
            for k, v in d.items()}


def domain_task(d):
    """real = 0, matched synthetic = 1, at the (game, side) level."""
    A, B = by_source(d, 'real'), by_source(d, 'synthetic_matched')
    merged = {k: (A[k] if k == 'cols' else
                  (A['X'] + B['X'] if k == 'X' else
                   A['y_move'] + B['y_move'] if k == 'y_move' else
                   np.concatenate([A[k], B[k]])))
              for k in A}
    y = np.array([0.0] * len(A['X']) + [1.0] * len(B['X']), dtype=np.float32)
    merged['y_game'] = y
    merged['y_move'] = [np.full(len(x), l, dtype=np.float32)
                        for x, l in zip(merged['X'], y)]
    return merged


def eval_game(model, d, idx, scaler):
    import torch
    model.eval()
    sc, y = [], []
    with torch.no_grad():
        for x, lens, _ym, yy, _sel in batches(d, idx, scaler, shuffle=False):
            logits, _ = model(x, lens)
            sc.extend(torch.sigmoid(logits).tolist())
            y.extend(yy.tolist())
    return np.array(sc), np.array(y)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--suffix', default='_v2')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--reps', type=int, default=1000)
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--out', default='../study_data/FINAL_q2_attribution.json')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    d = load_examples(dd, 'all', verbose=False, suffix=args.suffix)
    dom = domain_task(d)
    real = real_subset(d)
    di = grouped_split(dom['group'], seed=args.split_seed,
                       stratify=dom['y_game'])
    ri = grouped_split(real['group'], seed=args.split_seed,
                       stratify=real['y_game'])
    assert_folds_ok(dom, di, 'domain task')
    assert_folds_ok(real, ri, 'cheat task')
    print('  domain task: %d examples (%d synthetic_matched)'
          % (len(dom['X']), int(dom['y_game'].sum())))
    print('  cheat task : %d real examples, %d cheat-side'
          % (len(real['X']), int(real['y_game'].sum())), flush=True)

    res = {'domain': {}, 'cheat': {}}
    for fam in FAMILIES:
        # --- DOMAIN, game level
        aucs = []
        for s in range(args.seeds):
            m, sc = train(slice_cols(dom, fam), di['train'], di['val'],
                          mode='game', epochs=args.epochs, seed=s)
            p, y = eval_game(m, slice_cols(dom, fam), di['test'], sc)
            aucs.append(roc_auc_score(y, p))
        res['domain'][fam] = {'auc_mean': float(np.mean(aucs)),
                              'auc_sd': float(np.std(aucs))}

        # --- CHEAT, move level, player-clustered
        frames = []
        for s in range(args.seeds):
            m, sc = train(slice_cols(real, fam), ri['train'], ri['val'],
                          mode='move', epochs=args.epochs, seed=s)
            frames.append(move_scores(m, slice_cols(real, fam), ri['test'], sc))
        score = np.mean([f['score'] for f in frames], axis=0)
        lab, clus = frames[0]['label'], frames[0]['player']

        def fn(i):
            return auc_of(lab[i], score[i])
        v, info = C.bootstrap(fn, clus, reps=args.reps, seed=51)
        res['cheat'][fam] = C.summarise(fn(np.arange(len(lab))), v, info,
                                        fam, null=0.5)
        print('  %-8s DOMAIN %.4f +-%.4f   CHEAT %s'
              % (fam, res['domain'][fam]['auc_mean'],
                 res['domain'][fam]['auc_sd'], C.fmt(res['cheat'][fam])),
              flush=True)

    print('\n  provenance-vs-assistance profile (higher DOMAIN with lower '
          'CHEAT = a provenance channel)\n')
    print('  %-8s %10s %10s %12s' % ('family', 'DOMAIN', 'CHEAT', 'D - C'))
    for fam in FAMILIES:
        dv = res['domain'][fam]['auc_mean']
        cv = res['cheat'][fam]['point']
        print('  %-8s %10.4f %10.4f %+12.4f' % (fam, dv, cv, dv - cv))
        res['domain'][fam]['minus_cheat'] = float(dv - cv)

    with open(args.out if os.path.isabs(args.out)
              else os.path.join(here, args.out), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print('\n  wrote %s' % args.out)


if __name__ == '__main__':
    main()
