#!/usr/bin/env python3
"""
bootstrap_eval.py — player-clustered inference, replacing the seed-based test.

WHY THE OLD TEST WAS WRONG
--------------------------
Significance was previously computed with a paired t-test across 12 seeds. Each
seed varied both the model initialisation and the (player-grouped) train/test
partition, so it did capture some player-sampling variation — but the twelve
resamples share training data and are therefore strongly correlated. A t-test
assuming independence understates the variance, and there is no unbiased
estimator of the variance of cross-validation (Dietterich 1998; Bengio &
Grandvalet 2004). Those p-values were not valid scientific p-values.

WHAT REPLACES IT
----------------
The scientific question is whether the effect generalises to new PLAYERS, so
uncertainty must come from resampling players.

  1. Fix one player-grouped train/val/test split.
  2. Train each feature arm on the training players. Average predictions over
     several model seeds so that model-init noise is averaged out rather than
     confused with sampling noise.
  3. Bootstrap the TEST set by resampling PLAYERS with replacement, taking all
     of a sampled player's (game, side) examples together.
  4. Recompute the metric on each bootstrap replicate; report the percentile CI
     and a bootstrap p-value for the paired difference between arms.

Seeds remain, but only as a model-stability check.

TREND TEST
----------
Reporting five per-band tests and highlighting the one that reaches p<0.05 is
a multiple-comparisons problem, and it also understates the claim. The claim is
not "Maia helps in the top bucket" — it is that the incremental value of
human-likeness RISES with player strength. That is a trend, so it gets a trend
test: fit a slope of per-band advantage against band index within each bootstrap
replicate, and report the CI of that slope.

Usage
-----
  python bootstrap_eval.py --arms sf all --band 2200-2600 --reps 4000
  python bootstrap_eval.py --trend --reps 4000
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selieri_data import FEATURE_GROUPS, load_examples, grouped_split  # noqa: E402
from train_eval import train, predict, restrict, fpr_at_tpr  # noqa: E402

BANDS = ['1000-1300', '1300-1600', '1600-1900', '1900-2200', '2200-2600']


def subset(d, keep):
    return {k: (v if k == 'cols' else
                ([d['X'][i] for i in keep] if k == 'X' else
                 [d['y_move'][i] for i in keep] if k == 'y_move' else
                 np.array([v[i] for i in keep])))
            for k, v in d.items()}


def scores_for_arm(dd, arm, source, band, split_seed, model_seeds, epochs,
                   mode, suffix='_v2'):
    """Train ONCE on all bands; return test-set scores tagged by band.

    Training per band was the original design and it was wrong twice over. It
    left ~280 training examples per band, far too few for a BiLSTM, and it
    produced test folds containing a single class — the 1300-1600 band returned
    AUC = nan and crashed the run. It also answers the wrong question: the
    scientific claim is that ONE detector's advantage varies with player
    strength, so one model must be trained across all bands and then evaluated
    within each.
    """
    d = load_examples(dd, arm, verbose=False, suffix=suffix)
    d = restrict(d, source)
    if not d['X']:
        return None

    idx = grouped_split(d['group'], seed=split_seed, stratify=d['y_game'])
    acc = None
    for ms in model_seeds:
        model, sc = train(d, idx['train'], idx['val'], mode=mode,
                          epochs=epochs, seed=ms)
        s, y, _, _ = predict(model, d, idx['test'], sc, mode=mode)
        acc = s if acc is None else acc + s
    s = acc / len(model_seeds)          # average out model-init noise
    return {'score': s, 'y': y,
            'group': np.array(d['group'])[idx['test']],
            'band': np.array(d['band'])[idx['test']]}


def boot_indices(groups, rng):
    """Resample PLAYERS with replacement; take all of each player's examples."""
    uniq = np.unique(groups)
    picked = rng.choice(uniq, size=len(uniq), replace=True)
    by = {g: np.where(groups == g)[0] for g in uniq}
    return np.concatenate([by[g] for g in picked])


def safe_auc(y, s):
    if y.sum() == 0 or (1 - y).sum() == 0:
        return np.nan
    return roc_auc_score(y, s)


def boot_p(reps):
    """Two-sided bootstrap p-value for H0: the difference is zero.

    The previous form, 2 * min(P(d<=0), P(d>=0)), can exceed 1 whenever the
    replicate distribution has an atom at exactly zero — both tail masses then
    include that atom and sum above one. It printed p = 1.0353 for the
    1600-1900 band. Counting the atom as half to each side and clipping fixes
    it; ties at zero are also the reason atoms appear at all here, since small
    per-band folds produce many identical AUCs.
    """
    r = np.asarray(reps, dtype=float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float('nan')
    lo = (r < 0).mean() + 0.5 * (r == 0).mean()
    hi = (r > 0).mean() + 0.5 * (r == 0).mean()
    return float(min(1.0, 2.0 * min(lo, hi)))


def ci(v, lo=2.5, hi=97.5):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float('nan'), float('nan')
    return np.percentile(v, lo), np.percentile(v, hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--suffix', default='_v2',
                    help="feature-schema generation: '_v2' (with "
                         "Maia-3) or '' for the v1 files")
    ap.add_argument('--arms', nargs='+', default=['sf', 'all'],
                    help='baseline first, then the arm(s) compared against it')
    ap.add_argument('--source', default='real')
    ap.add_argument('--band', default='2200-2600')
    ap.add_argument('--trend', action='store_true',
                    help='test the Elo trend in the advantage instead of one band')
    ap.add_argument('--reps', type=int, default=4000)
    ap.add_argument('--model-seeds', type=int, default=3)
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--mode', default='move', choices=['move', 'game'])
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(here, args.data_dir)
    ms = list(range(args.split_seed, args.split_seed + args.model_seeds))
    rng = np.random.RandomState(12345)
    results = {}

    print(f'  arms={args.arms}  source={args.source}  '
          f'{"trend over bands" if args.trend else "band=" + args.band}')
    print(f'  {args.reps} player-clustered bootstrap replicates, '
          f'{args.model_seeds} model seeds averaged')
    print()

    # One model per arm, trained across all bands, evaluated within each.
    scored = {}
    for arm in args.arms:
        r = scores_for_arm(dd, arm, args.source, 'all', args.split_seed,
                           ms, args.epochs, args.mode, suffix=args.suffix)
        if r is None:
            raise SystemExit(f'no data for arm {arm}')
        scored[arm] = r
    base = args.arms[0]
    others = args.arms[1:]
    n_test = len(scored[base]['y'])
    print(f'  test set: {n_test} examples, '
          f'{len(np.unique(scored[base]["group"]))} players')
    print()

    bands = BANDS if args.trend else [args.band]
    per_band = {}
    for b in bands:
        m = scored[base]['band'] == b
        if m.sum() < 20:
            print(f'  {b}: only {int(m.sum())} test examples, skipped')
            continue
        if scored[base]['y'][m].sum() == 0 or (1 - scored[base]['y'][m]).sum() == 0:
            print(f'  {b}: single-class test fold, skipped')
            continue
        per_band[b] = {a: {'y': scored[a]['y'][m], 'score': scored[a]['score'][m],
                           'group': scored[a]['group'][m]}
                       for a in args.arms}
    if not per_band:
        raise SystemExit('no usable bands')

    # ---- per-band bootstrap
    print(f'  {"band":12s} {"arm":10s} {"AUC":>7s}  {"dAUC vs " + base:>14s}  '
          f'{"95% CI":>18s}  {"p":>7s}')
    print('  ' + '-' * 72)
    band_deltas = {o: {} for o in others}
    for b, got in per_band.items():
        g = got[base]
        obs_base = safe_auc(g['y'], g['score'])
        print(f'  {b:12s} {base:10s} {obs_base:7.4f}')
        for o in others:
            h = got[o]
            obs = safe_auc(h['y'], h['score']) - obs_base
            reps = []
            for _ in range(args.reps):
                bi = boot_indices(g['group'], rng)
                a = safe_auc(g['y'][bi], g['score'][bi])
                c = safe_auc(h['y'][bi], h['score'][bi])
                if np.isfinite(a) and np.isfinite(c):
                    reps.append(c - a)
            reps = np.array(reps, dtype=float)
            if reps.size < args.reps // 4:
                print(f'  {"":12s} {o:10s} too many degenerate replicates, skipped')
                continue
            lo, hi = ci(reps)
            # bootstrap p: how often does the replicate cross zero
            p = boot_p(reps)
            band_deltas[o][b] = reps
            print(f'  {"":12s} {o:10s} {safe_auc(h["y"], h["score"]):7.4f}  '
                  f'{obs:+14.4f}  [{lo:+.4f},{hi:+.4f}]  {p:7.4f}')
            results[f'{b}|{o}'] = {'delta': float(obs), 'ci': [float(lo), float(hi)],
                                   'p': float(p)}
    print()

    # ---- trend
    if args.trend:
        print('  TREND: does the advantage rise with rating band?')
        print(f'  {"arm":10s} {"slope/band":>12s}  {"95% CI":>20s}  {"p":>7s}')
        print('  ' + '-' * 55)
        for o in others:
            bs = [b for b in BANDS if b in band_deltas[o]]
            if len(bs) < 3:
                continue
            x = np.arange(len(bs), dtype=float)
            x = x - x.mean()
            k = min(len(band_deltas[o][b]) for b in bs)
            M = np.vstack([band_deltas[o][b][:k] for b in bs])   # bands x reps
            slopes = (x[:, None] * M).sum(0) / (x ** 2).sum()
            obs = float(np.nanmean(slopes))
            lo, hi = ci(slopes)
            p = boot_p(slopes)
            print(f'  {o:10s} {obs:+12.5f}  [{lo:+.5f},{hi:+.5f}]  {p:7.4f}')
            results[f'trend|{o}'] = {'slope': obs, 'ci': [float(lo), float(hi)],
                                     'p': float(p)}
        print()
        print('  A positive slope with a CI excluding zero supports the stated')
        print('  hypothesis directly, rather than resting on one band reaching')
        print('  significance out of five tested.')

    if args.out:
        out = args.out if os.path.isabs(args.out) else os.path.join(here, args.out)
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=float)
        print(f'\n  -> {out}')


if __name__ == '__main__':
    main()
