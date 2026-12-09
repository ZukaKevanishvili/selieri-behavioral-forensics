#!/usr/bin/env python3
"""
ablation.py — attribute the Q1 gain to the feature family that actually earns it.

The headline Q1 result compares a full stack against Stockfish-at-three-depths.
That leaves the credit ambiguous: some of the gain may come from better
engine-derived features rather than from human-likeness at all. This ladder
starts from the faithful Irwin baseline and adds one family at a time, on the
FROZEN splits and the same clustered protocol as Q1.

Nothing is tuned here. Same corpus, same split seed, same epochs, same model.

TWO DECISIONS THAT SHAPE THE LADDER
-----------------------------------

1. EASE IS EXPLORATORY, NOT PRIMARY. Its implementation could not be verified
   against the original source: matstc's blog publishes the formula as an
   image, and the author's Colab notebook requires a login. The parameters
   (alpha=1/3, beta=1.5) and the symbol meanings are confirmed from the post's
   text, but the functional form in `extract_features.ease()` is a
   reconstruction. An unverifiable metric cannot carry a primary claim, so the
   primary ladder omits Ease and the Ease stacks are reported separately.

2. EASE USES THE MAIA-2 POLICY ONLY. The extractor writes two Ease blocks: one
   built on the Maia-1 policy (`ease1100..ease1900`, `ease_slope`) and one on
   Maia-2 (`ease2_*`). Maia-1 is excluded from all primary results, and the
   Maia-1-derived Ease columns are Maia-1 features by any reasonable reading,
   so only the Maia-2 block is used. This is stated because it makes the Ease
   rows here not directly comparable to an Ease implementation built on Maia-1.

Sharpness uses the CORRECTED bounded implementation (WDL_MAX_S = 4.0 with a
draw-probability floor); the old unbounded version reached 5.07e26 and would
have dominated any scaler it entered.
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import (assert_folds_ok, auc_of, move_scores,
                        real_subset)  # noqa: E402
from selieri_data import (FEATURE_GROUPS, MAIA2_PROBES, grouped_split,
                          load_examples)  # noqa: E402
from train_eval import train  # noqa: E402

IRWIN = FEATURE_GROUPS['irwin']

# Irwin's own design is single-depth, so the sharpness added here is taken at
# the same depth as the baseline rather than across all three. Adding three
# depths at once would confound "sharpness helps" with "more depths help".
SHARP = ['SF_D20_Sharpness']

# Maia-2-derived Ease only. See module docstring.
EASE2 = [f'ease2_{lv}' for lv in MAIA2_PROBES] + ['ease2_slope']

MAIA2 = FEATURE_GROUPS['maia2']
MAIA3 = FEATURE_GROUPS['maia3']

# The full multi-depth Stockfish stack. NOT in the requested ladder, but it has
# to be here: "the best non-Maia baseline" must be identified from the data, and
# this stack scores 0.9526 in Q1 against a single-depth Irwin baseline. Measuring
# Maia's contribution only against Irwin+sharpness would credit it with the gain
# that actually comes from adding depth tiers, which is precisely the confound
# this ablation exists to remove.
SF_ALL = FEATURE_GROUPS['sf']

STACKS = {
    # ---- primary ladder (Ease-free)
    '1_irwin':                    IRWIN,
    '2_irwin+sharp':              IRWIN + SHARP,
    '2b_sf_all_depths':           SF_ALL,
    '2c_sf_all+maia2':            SF_ALL + MAIA2,
    '2d_sf_all+maia3':            SF_ALL + MAIA3,
    '5p_irwin+sharp+maia2':       IRWIN + SHARP + MAIA2,
    '6p_irwin+sharp+maia3':       IRWIN + SHARP + MAIA3,
    '7p_irwin+sharp+maia2+maia3': IRWIN + SHARP + MAIA2 + MAIA3,
    # ---- exploratory (contain unverified Ease)
    '3_irwin+ease':               IRWIN + EASE2,
    '4_irwin+sharp+ease':         IRWIN + SHARP + EASE2,
    '5_irwin+sharp+ease+maia2':   IRWIN + SHARP + EASE2 + MAIA2,
    '6_irwin+sharp+ease+maia3':   IRWIN + SHARP + EASE2 + MAIA3,
    '7_irwin+sharp+ease+m2+m3':   IRWIN + SHARP + EASE2 + MAIA2 + MAIA3,
}

PRIMARY = ['1_irwin', '2_irwin+sharp', '2b_sf_all_depths',
           '5p_irwin+sharp+maia2', '6p_irwin+sharp+maia3',
           '7p_irwin+sharp+maia2+maia3', '2c_sf_all+maia2', '2d_sf_all+maia3']
NON_MAIA = ['1_irwin', '2_irwin+sharp', '2b_sf_all_depths']
EXPLORATORY = ['3_irwin+ease', '4_irwin+sharp+ease', '5_irwin+sharp+ease+maia2',
               '6_irwin+sharp+ease+maia3', '7_irwin+sharp+ease+m2+m3']

BASELINE = '1_irwin'
TPR_TARGETS = [0.90, 0.95]
FPR_TARGETS = [0.01, 0.05, 0.10]


def slice_by_cols(d, cols):
    ci = {c: i for i, c in enumerate(d['cols'])}
    missing = [c for c in cols if c not in ci]
    if missing:
        raise SystemExit(f'missing columns: {missing[:5]}')
    sel = np.array([ci[c] for c in cols], dtype=int)
    out = dict(d)
    out['X'] = [x[:, sel] for x in d['X']]
    out['cols'] = list(cols)
    return out


def fpr_at_tpr(y, s, target):
    y = np.asarray(y)
    s = np.asarray(s)
    if y.sum() == 0 or (1 - y).sum() == 0:
        return float('nan')
    o = np.argsort(-s)
    y = y[o]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    tpr = tp / y.sum()
    fpr = fp / (1 - y).sum()
    hit = np.searchsorted(tpr, target, side='left')
    return 1.0 if hit >= len(fpr) else float(fpr[hit])


def tpr_at_fpr(y, s, target):
    """Detection rate at a fixed false-positive budget.

    This is the operationally meaningful direction for anti-cheat: an operator
    fixes the false-accusation rate they can tolerate and asks what fraction of
    assisted moves they catch.
    """
    y = np.asarray(y)
    s = np.asarray(s)
    if y.sum() == 0 or (1 - y).sum() == 0:
        return float('nan')
    o = np.argsort(-s)
    y = y[o]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    tpr = tp / y.sum()
    fpr = fp / (1 - y).sum()
    ok = np.flatnonzero(fpr <= target)
    return float(tpr[ok[-1]]) if len(ok) else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--suffix', default='_v2')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--out', default='../study_data/FINAL_ablation.json')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    d = real_subset(load_examples(dd, 'all', verbose=False, suffix=args.suffix))
    idx = grouped_split(d['group'], seed=args.split_seed, stratify=d['y_game'])
    folds = assert_folds_ok(d, idx, 'ablation')
    print('  real arm: %d examples, %d players' % (len(d['X']),
                                                   len(set(d['group']))))
    print('  FROZEN split seed %d — test %d examples, %.1f%% cheat-side'
          % (args.split_seed, folds['test']['n'],
             100 * folds['test']['pos_frac']), flush=True)
    print('  Ease: EXPLORATORY (implementation unverifiable against source);'
          ' Maia-2-derived block only\n', flush=True)

    frames = {}
    for name, cols in STACKS.items():
        ds = slice_by_cols(d, cols)
        fs = []
        for s in range(args.seeds):
            m, sc = train(ds, idx['train'], idx['val'], mode='move',
                          epochs=args.epochs, seed=s)
            fs.append(move_scores(m, ds, idx['test'], sc))
        f = fs[0]
        f['score'] = np.mean([x['score'] for x in fs], axis=0)
        frames[name] = f
        print('  trained %-28s %3d cols' % (name, len(cols)), flush=True)

    lab = frames[BASELINE]['label']
    clus = frames[BASELINE]['player']
    res = {'split_seed': args.split_seed, 'folds': folds,
           'n_test_moves': int(len(lab)), 'n_test_injected': int(lab.sum()),
           'n_test_players': int(len(set(clus))),
           'ease_status': 'EXPLORATORY — formula published as an image, author '
                          'Colab requires login; implementation is a '
                          'reconstruction. Maia-2-derived block only.',
           'stacks': {}}

    for name in STACKS:
        sc = frames[name]['score']

        def fn(i, sc=sc):
            return auc_of(lab[i], sc[i])
        v, info = C.bootstrap(fn, clus, reps=args.reps, seed=81)
        blk = C.summarise(fn(np.arange(len(lab))), v, info, name, null=0.5)
        blk['n_cols'] = len(STACKS[name])
        blk['tier'] = 'primary' if name in PRIMARY else 'exploratory'
        # Operating points get clustered intervals too. A threshold metric is
        # far noisier than AUC — it turns on a handful of scores near the cut —
        # so a bare point estimate overstates its precision.
        for t in TPR_TARGETS:
            k = 'fpr@tpr%d' % int(t * 100)
            blk[k] = float(fpr_at_tpr(lab, sc, t))

            def g(i, sc=sc, t=t):
                return fpr_at_tpr(lab[i], sc[i], t)
            vv, _ii = C.bootstrap(g, clus, reps=args.reps, seed=85)
            blk[k + '_ci'] = list(C.ci(vv))
        for t in FPR_TARGETS:
            tp = float(tpr_at_fpr(lab, sc, t))
            k = 'tpr@fpr%d' % int(t * 100)
            blk[k] = tp
            blk['fnr@fpr%d' % int(t * 100)] = 1.0 - tp

            def h(i, sc=sc, t=t):
                return tpr_at_fpr(lab[i], sc[i], t)
            vv, _ii = C.bootstrap(h, clus, reps=args.reps, seed=86)
            lo, hi = C.ci(vv)
            blk[k + '_ci'] = [lo, hi]
            blk['fnr@fpr%d_ci' % int(t * 100)] = [1.0 - hi, 1.0 - lo]
        res['stacks'][name] = blk

    # ---- deltas vs the Irwin baseline, paired on identical resamples
    res['delta_vs_irwin'] = {}
    for name in STACKS:
        if name == BASELINE:
            continue
        a, b = frames[name]['score'], frames[BASELINE]['score']
        pt = auc_of(lab, a) - auc_of(lab, b)
        vv, ii = C.paired_delta(lambda i: auc_of(lab[i], a[i]),
                                lambda i: auc_of(lab[i], b[i]),
                                clus, reps=args.reps, seed=82)
        res['delta_vs_irwin'][name] = C.summarise(pt, vv, ii, name)

    # ---- incremental gains: each answers one of the stated questions
    # "best non-Maia baseline" is chosen by measured AUC, not by assumption
    best_nm = max(NON_MAIA, key=lambda n: res['stacks'][n]['point'])
    res['best_non_maia'] = best_nm
    print('  best non-Maia baseline by measured AUC: %s (%.4f)'
          % (best_nm, res['stacks'][best_nm]['point']), flush=True)

    steps = [
        ('Q1 sharpness over Irwin', '2_irwin+sharp', '1_irwin'),
        ('depth tiers over Irwin+sharp', '2b_sf_all_depths', '2_irwin+sharp'),
        ('Q3 Maia-2 over BEST non-Maia', '2c_sf_all+maia2', best_nm),
        ('Q4 Maia-3 over BEST non-Maia', '2d_sf_all+maia3', best_nm),
        ('Q2 Ease over Irwin+sharp (EXPLORATORY)',
         '4_irwin+sharp+ease', '2_irwin+sharp'),
        ('Maia-2 over Irwin+sharp (weak baseline)',
         '5p_irwin+sharp+maia2', '2_irwin+sharp'),
        ('Maia-3 over Irwin+sharp (weak baseline)',
         '6p_irwin+sharp+maia3', '2_irwin+sharp'),
        ('Q5 both Maia over Maia-2 alone',
         '7p_irwin+sharp+maia2+maia3', '5p_irwin+sharp+maia2'),
        ('Q5 both Maia over Maia-3 alone',
         '7p_irwin+sharp+maia2+maia3', '6p_irwin+sharp+maia3'),
    ]
    res['incremental'] = {}
    for label, hi, lo in steps:
        if hi not in frames or lo not in frames:
            continue
        a, b = frames[hi]['score'], frames[lo]['score']
        pt = auc_of(lab, a) - auc_of(lab, b)
        vv, ii = C.paired_delta(lambda i: auc_of(lab[i], a[i]),
                                lambda i: auc_of(lab[i], b[i]),
                                clus, reps=args.reps, seed=83)
        res['incremental'][label] = dict(C.summarise(pt, vv, ii, label),
                                         high=hi, low=lo)

    # ---- Q6: false positives saved at fixed TPR, clustered
    res['fpr_reduction'] = {}
    for tgt in TPR_TARGETS:
        for maia in ('5p_irwin+sharp+maia2', '6p_irwin+sharp+maia3',
                     '7p_irwin+sharp+maia2+maia3',
                     '2c_sf_all+maia2', '2d_sf_all+maia3'):
            # Maia stacks built on Irwin are compared to Irwin+sharpness; those
            # built on the full Stockfish stack are compared to it, so each
            # comparison isolates Maia rather than the baseline difference.
            ref = best_nm if maia.startswith('2') else '2_irwin+sharp'
            a, b = frames[maia]['score'], frames[ref]['score']

            def rel(i, a=a, b=b, t=tgt):
                fb = fpr_at_tpr(lab[i], b[i], t)
                fa = fpr_at_tpr(lab[i], a[i], t)
                if not np.isfinite(fa) or not np.isfinite(fb) or fb <= 0:
                    return float('nan')
                return (fb - fa) / fb
            pt = rel(np.arange(len(lab)))
            vv, ii = C.bootstrap(rel, clus, reps=args.reps, seed=84)
            res['fpr_reduction']['%s@tpr%d' % (maia, int(tgt * 100))] = \
                C.summarise(pt, vv, ii, 'relative FPR reduction')

    # ---- paired gain in detection at a fixed 1% false-positive budget.
    # This is the operating point an anti-cheat system actually runs at, and
    # the AUC delta badly understates what happens there.
    res['tpr_gain_at_fpr1'] = {}
    for maia in ('2c_sf_all+maia2', '2d_sf_all+maia3',
                 '5p_irwin+sharp+maia2', '6p_irwin+sharp+maia3'):
        ref = best_nm if maia.startswith('2') else '2_irwin+sharp'
        a, b = frames[maia]['score'], frames[ref]['score']
        pt = tpr_at_fpr(lab, a, 0.01) - tpr_at_fpr(lab, b, 0.01)
        vv, ii = C.paired_delta(lambda i: tpr_at_fpr(lab[i], a[i], 0.01),
                                lambda i: tpr_at_fpr(lab[i], b[i], 0.01),
                                clus, reps=args.reps, seed=87)
        res['tpr_gain_at_fpr1']['%s vs %s' % (maia, ref)] = \
            C.summarise(pt, vv, ii, 'TPR gain at 1%% FPR')

    # ------------------------------------------------------------- report
    def show(names, title):
        print('\n### %s\n' % title)
        print('  %-28s %4s %24s %9s %9s %9s %9s %9s'
              % ('stack', 'cols', 'AUC [95% CI]', 'FPR@90', 'FPR@95',
                 'TPR@1%', 'TPR@5%', 'TPR@10%'))
        for n in names:
            b = res['stacks'][n]
            print('  %-28s %4d %24s %9.4f %9.4f %9.4f %9.4f %9.4f'
                  % (n, b['n_cols'],
                     '%.4f [%.4f, %.4f]' % (b['point'], b['ci_lo'], b['ci_hi']),
                     b['fpr@tpr90'], b['fpr@tpr95'],
                     b['tpr@fpr1'], b['tpr@fpr5'], b['tpr@fpr10']))

    show(PRIMARY, 'PRIMARY LADDER (Ease excluded — unverifiable)')
    show(EXPLORATORY, 'EXPLORATORY (contains unverified Ease)')

    print('\n### delta AUC vs Irwin baseline (paired, player-clustered)\n')
    for n in PRIMARY + EXPLORATORY:
        if n == BASELINE:
            continue
        print('  %-28s %s' % (n, C.fmt(res['delta_vs_irwin'][n])))

    print('\n### incremental gain from each family\n')
    for label in [s[0] for s in steps]:
        if label in res['incremental']:
            print('  %-42s %s' % (label, C.fmt(res['incremental'][label])))

    print('\n### detection gain at a fixed 1% false-positive budget\n')
    for k, v in res['tpr_gain_at_fpr1'].items():
        print('  %-46s %s' % (k, C.fmt(v, 3)))

    print('\n### relative false-positive reduction from Maia, '
          'over the stated baseline\n')
    for k, v in res['fpr_reduction'].items():
        print('  %-42s %s' % (k, C.fmt(v, 3)))

    with open(args.out if os.path.isabs(args.out)
              else os.path.join(here, args.out), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print('\n  wrote %s' % args.out)


if __name__ == '__main__':
    main()
