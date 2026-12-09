#!/usr/bin/env python3
"""
transfer_by_band.py — synthetic/hybrid -> real transfer, split by rating band.

Required by the generator-support restriction. The Maia-1 ladder tops out at
1900, so the synthetic and hybrid arms contain no genuine 1900+ play: any
transfer measured on real 1900-2200 or 2200-2600 games is EXTRAPOLATION beyond
the generator's support, and cannot support a confirmatory claim about whether
synthetic humans substitute for real ones.

Pooled transfer numbers silently average the supported and unsupported bands
together. This reports them apart, and marks every band above 1900 as out of
support so no confirmatory claim can be read off it by accident.

Real -> real is included per band as the in-domain ceiling, since transfer
quality only means something relative to what is achievable on that band at
all.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import (auc_of, move_scores, real_subset, slice_cols)  # noqa: E402
from selieri_data import grouped_split, load_examples  # noqa: E402
from train_eval import train  # noqa: E402

# The Maia-1 ladder's ceiling. Bands whose lower edge is at or above this are
# outside anything the generator can produce.
LADDER_MAX = 1900
STACK = 'clean'


def by_source(d, *srcs):
    keep = [i for i, s in enumerate(d['source']) if s in srcs]
    return {k: (v if k == 'cols' else
                ([d['X'][i] for i in keep] if k == 'X' else
                 [d['y_move'][i] for i in keep] if k == 'y_move' else
                 np.array([v[i] for i in keep])))
            for k, v in d.items()}


def in_support(band):
    return int(band.split('-')[0]) < LADDER_MAX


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
    ap.add_argument('--out', default='../study_data/FINAL_transfer_by_band.json')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    d = load_examples(dd, args.stack, verbose=False, suffix=args.suffix)
    real = real_subset(d)
    ri = grouped_split(real['group'], seed=args.split_seed,
                       stratify=real['y_game'])
    print('  real test fold: %d examples' % len(ri['test']), flush=True)

    res = {'stack': args.stack, 'ladder_max': LADDER_MAX, 'arms': {}}
    frames = {}

    for arm, srcs in (('real', ('real',)),
                      ('synthetic', ('synthetic',)),
                      ('synthetic_matched', ('synthetic_matched',)),
                      ('hybrid', ('hybrid',))):
        tr = real if arm == 'real' else by_source(d, *srcs)
        if not tr['X']:
            continue
        ti = ri if arm == 'real' else grouped_split(
            tr['group'], seed=args.split_seed, stratify=tr['y_game'])
        fs = []
        for s in range(args.seeds):
            m, sc = train(slice_cols(tr, args.stack), ti['train'], ti['val'],
                          mode='move', epochs=args.epochs, seed=s)
            # always evaluated on the SAME held-out real fold
            fs.append(move_scores(m, slice_cols(real, args.stack),
                                  ri['test'], sc))
        f = fs[0]
        f['score'] = np.mean([x['score'] for x in fs], axis=0)
        frames[arm] = f
        print('  trained %s (%d examples)' % (arm, len(ti['train'])),
              flush=True)

    bands = sorted({b for b in frames['real']['band'] if b != 'unknown'},
                   key=lambda b: int(b.split('-')[0]))

    print('\n### transfer to the same held-out REAL fold, by band\n')
    hdr = '  %-12s %8s %8s' % ('band', 'support', 'n_moves')
    for a in frames:
        hdr += '%24s' % a
    print(hdr)
    for b in ['pooled'] + bands:
        mask = None if b == 'pooled' else (frames['real']['band'] == b)
        n = len(frames['real']['label']) if mask is None else int(mask.sum())
        sup = ('-' if b == 'pooled'
               else ('IN' if in_support(b) else 'OUT'))
        row = '  %-12s %8s %8d' % (b, sup, n)
        res['arms'].setdefault(b, {'in_support': None if b == 'pooled'
                                   else in_support(b), 'n_moves': n})
        for a, f in frames.items():
            lab = f['label'] if mask is None else f['label'][mask]
            sco = f['score'] if mask is None else f['score'][mask]
            clus = f['player'] if mask is None else f['player'][mask]

            def fn(i):
                return auc_of(lab[i], sco[i])
            pt = fn(np.arange(len(lab)))
            v, info = C.bootstrap(fn, clus, reps=args.reps, seed=71)
            s = C.summarise(pt, v, info, f'{a}@{b}')
            res['arms'][b][a] = s
            row += '%24s' % ('%.4f [%.3f,%.3f]'
                             % (s['point'], s['ci_lo'], s['ci_hi'])
                             if np.isfinite(s['point']) else 'n/a')
        print(row, flush=True)

    print('\n  IN  = the generator can produce play at this strength')
    print('  OUT = beyond the Maia-1 ladder ceiling of %d; EXTRAPOLATION, '
          'not a confirmatory result' % LADDER_MAX)

    print('\n### confirmatory summary, supported bands only (< %d)\n'
          % LADDER_MAX)
    sup_bands = [b for b in bands if in_support(b)]
    for a in frames:
        pts = [res['arms'][b][a]['point'] for b in sup_bands
               if np.isfinite(res['arms'][b][a]['point'])]
        if pts:
            print('  %-20s mean AUC over %s = %.4f'
                  % (a, sup_bands, float(np.mean(pts))))
            res.setdefault('confirmatory_in_support', {})[a] = float(
                np.mean(pts))

    with open(args.out if os.path.isabs(args.out)
              else os.path.join(here, args.out), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print('\n  wrote %s' % args.out)


if __name__ == '__main__':
    main()
