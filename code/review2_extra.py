#!/usr/bin/env python3
"""
review2_extra.py — further second-round (CMC) reviewer analyses. Frozen inputs,
frozen split; outputs only to ../study_data/review2/.

  interchange  R3.9  statistical equivalence vs practical interchangeability:
               synthetic-trained vs real-trained clean stack inside generator
               support, compared at a 1% FPR operating point whose threshold is
               fixed on clean real validation plies (only negatives are needed
               to set an FPR, and clean real play is plentiful), plus margin
               sensitivity of the equivalence verdict.
  external     R1.1 / R3.4  the 13 games in which BOTH sides were later
               sanctioned: AUC with and without them (hybrid and synthetic
               whole-game models, retrained exactly as pergame_final.py).
  context      R3.11  architecture comparison under equivalent context: the
               gradient-boosted tree receives, for every ply, summaries of the
               whole game side (mean/max/min/sd of every column) and the
               features of the two previous and two following plies of the
               same side, i.e. the information a bidirectional sequence model
               can read.

  python review2_extra.py --what interchange external context
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import auc_of, move_scores, real_subset  # noqa: E402
from pergame_final import account_index, game_scores, paired_analysis  # noqa: E402
from review2_q1 import rates, thr_at_fpr  # noqa: E402
from reviewer_experiments import by_source, slice_cols  # noqa: E402
from selieri_data import FEATURE_GROUPS, grouped_split, load_examples  # noqa: E402
from train_eval import fpr_at_tpr, train  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, '..', 'study_data')
OD = os.path.join(DD, 'review2')
REPS = 2000


def interchange(d):
    real = by_source(d, 'real')
    idx = grouped_split(real['group'], seed=42, stratify=real['y_game'])
    cols = FEATURE_GROUPS['clean']
    test, val = {}, {}
    for arm in ('real', 'synthetic'):
        tr = real if arm == 'real' else by_source(d, 'synthetic')
        ti = idx if arm == 'real' else grouped_split(
            tr['group'], seed=42, stratify=tr['y_game'])
        ts, vs = [], []
        for s in range(3):
            m, sc = train(slice_cols(tr, cols), ti['train'], ti['val'],
                          mode='move', epochs=20, seed=s)
            ts.append(move_scores(m, slice_cols(real, cols), idx['test'], sc))
            vs.append(move_scores(m, slice_cols(real, cols), idx['val'], sc))
            print('  interchange %s seed %d' % (arm, s), flush=True)
        for frs, store in ((ts, test), (vs, val)):
            b = dict(frs[0])
            b['score'] = np.mean([f['score'] for f in frs], axis=0)
            store[arm] = b

    def insup(fr):
        return np.array([int(b.split('-')[0]) < 1900 for b in fr['band']])
    mt, mv = insup(test['real']), insup(val['real'])
    y, cl = test['real']['label'][mt], test['real']['player'][mt]
    out = {'n_in_support_test_plies': int(mt.sum()),
           'n_in_support_injected': int(y.sum())}
    a, b = test['synthetic']['score'][mt], test['real']['score'][mt]
    out['auc_synthetic'] = auc_of(y, a)
    out['auc_real'] = auc_of(y, b)
    v, info = C.paired_delta(lambda i: auc_of(y[i], a[i]),
                             lambda i: auc_of(y[i], b[i]), cl, reps=REPS,
                             seed=93)
    vv = np.asarray(v)[np.isfinite(v)]
    out['auc_diff'] = C.summarise(out['auc_synthetic'] - out['auc_real'],
                                  v, info, 'synthetic - real AUC in support')
    q = {p: float(np.percentile(vv, p)) for p in (2.5, 5, 95, 97.5)}
    out['percentiles'] = q
    out['margin_sensitivity'] = {
        str(dm): {'non_inferior': q[5] > -dm,
                  'equivalent_90ci_tost': q[5] > -dm and q[95] < dm,
                  'equivalent_95ci': q[2.5] > -dm and q[97.5] < dm}
        for dm in (0.005, 0.0075, 0.01, 0.015, 0.02)}
    out['smallest_margin'] = {
        'non_inferiority': -q[5], 'tost_90': max(-q[5], q[95]),
        'two_sided_95': max(-q[2.5], q[97.5])}

    # operating point: threshold on clean in-support REAL validation plies
    yv = val['real']['label'][mv]
    op = {}
    for arm in ('synthetic', 'real'):
        thr = thr_at_fpr(yv, val[arm]['score'][mv], 0.01)
        r = rates(y, test[arm]['score'][mt], thr)
        r['threshold'] = thr
        op[arm] = r
    sa, sb = test['synthetic']['score'][mt], test['real']['score'][mt]
    ta, tb = op['synthetic']['threshold'], op['real']['threshold']
    pt = op['synthetic']['tpr'] - op['real']['tpr']
    v, info = C.paired_delta(lambda i: rates(y[i], sa[i], ta)['tpr'],
                             lambda i: rates(y[i], sb[i], tb)['tpr'],
                             cl, reps=REPS, seed=94)
    out['tpr_at_1pct_val_fixed'] = op
    out['tpr_diff'] = C.summarise(pt, v, info, 'synthetic - real TPR@1%FPR')
    # the same TPR difference for the Q1 human-likeness increment, for scale
    print('  interchange:', json.dumps({k: out[k] for k in (
        'auc_synthetic', 'auc_real', 'smallest_margin')}, default=float),
        '\n  TPR synth %.4f real %.4f diff %s'
        % (op['synthetic']['tpr'], op['real']['tpr'], C.fmt(out['tpr_diff'])),
        flush=True)
    return out


def external(d, stack='clean'):
    acct = account_index(DD)
    val = by_source(d, 'validation')
    accounts = np.array([acct.get((s, sd), f'{s}:{sd}')
                         for s, sd in zip(val['site'], val['side'])])
    yv = val['y_game']
    # games in which both sides carry the sanctioned label
    by_site = {}
    for i, s in enumerate(val['site']):
        by_site.setdefault(s, []).append(i)
    both = {s for s, ii in by_site.items()
            if len(ii) == 2 and all(yv[i] == 1 for i in ii)}
    keep = np.array([s not in both for s in val['site']])
    out = {'n_games': len(by_site), 'n_both_sanctioned_games': len(both),
           'n_examples': int(len(yv)), 'n_pos': int(yv.sum()),
           'n_examples_excl': int(keep.sum()),
           'n_pos_excl': int(yv[keep].sum()),
           'n_neg_accounts': len(set(accounts[yv == 0])),
           'n_pos_accounts': len(set(accounts[yv == 1])),
           'n_pos_accounts_excl': len(set(accounts[(yv == 1) & keep])),
           'arms': {}}
    for arm in ('hybrid', 'synthetic'):
        tr = by_source(d, arm)
        ti = grouped_split(tr['group'], seed=42, stratify=tr['y_game'])
        preds = []
        for s in range(3):
            m, sc = train(slice_cols(tr, FEATURE_GROUPS[stack]), ti['train'],
                          ti['val'], mode='game', epochs=20, seed=s)
            preds.append(game_scores(m, slice_cols(val, FEATURE_GROUPS[stack]),
                                     np.arange(len(val['X'])), sc))
        score = np.mean([p[0] for p in preds], axis=0)
        y, site = preds[0][1], preds[0][2]
        assert np.array_equal(y, yv)
        blk = {}
        for name, m in (('all', np.ones(len(y), bool)), ('excl_both', keep)):
            yy, ss, aa = y[m], score[m], accounts[m]

            def f(i, yy=yy, ss=ss):
                if yy[i].sum() == 0 or (1 - yy[i]).sum() == 0:
                    return float('nan')
                return float(roc_auc_score(yy[i], ss[i]))
            v, info = C.bootstrap(f, aa, reps=REPS, seed=41)
            blk[name] = {'auc': C.summarise(f(np.arange(len(yy))), v, info,
                                            f'{arm}/{name}', null=0.5),
                         'fpr@90': float(fpr_at_tpr(yy, ss, 0.90))}
        blk['paired'] = paired_analysis(score, y, site, REPS)
        out['arms'][arm] = blk
        print('  external %s: all %s | excl both %s | paired n=%s'
              % (arm, C.fmt(blk['all']['auc']), C.fmt(blk['excl_both']['auc']),
                 blk['paired']['n_pairs'] if blk['paired'] else 0), flush=True)
    return out


def context_design(d, idx, cols):
    ci = {c: i for i, c in enumerate(d['cols'])}
    sel = np.array([ci[c] for c in cols], dtype=int)
    X, y, g = [], [], []
    for ex in idx:
        M = np.nan_to_num(d['X'][ex])[:, sel]
        T = M.shape[0]
        summ = np.concatenate([M.mean(0), M.max(0), M.min(0), M.std(0)])
        summ = np.repeat(summ[None, :], T, axis=0)
        pad = np.zeros((2, M.shape[1]), dtype=M.dtype)
        P = np.concatenate([pad, M, pad])
        lags = [P[2 + k:2 + k + T] for k in (-2, -1, 1, 2)]
        X.append(np.concatenate([M] + lags + [summ], axis=1))
        y.append(d['y_move'][ex])
        g.extend([str(d['group'][ex])] * T)
    return np.concatenate(X), np.concatenate(y).astype(int), np.array(g)


def context(d):
    from sklearn.ensemble import HistGradientBoostingClassifier
    real = by_source(d, 'real')
    idx = grouped_split(real['group'], seed=42, stratify=real['y_game'])
    scores, out = {}, {}
    for stack in ('sf', 'sf+maia2'):
        cols = FEATURE_GROUPS[stack]
        Xtr, ytr, _ = context_design(real, idx['train'], cols)
        Xte, yte, gte = context_design(real, idx['test'], cols)
        ss = []
        for seed in range(3):
            m = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.08, max_depth=6,
                early_stopping=True, validation_fraction=0.15,
                random_state=seed)
            m.fit(Xtr, ytr)
            ss.append(m.predict_proba(Xte)[:, 1])
        scores[stack] = np.mean(ss, axis=0)
        f = lambda i, s=scores[stack]: auc_of(yte[i], s[i])
        v, info = C.bootstrap(f, gte, reps=REPS, seed=91)
        out[stack] = C.summarise(f(np.arange(len(yte))), v, info, stack,
                                 null=0.5)
        out[stack]['n_features'] = int(Xtr.shape[1])
        print('  context GBT %-9s %s (%d features)'
              % (stack, C.fmt(out[stack]), Xtr.shape[1]), flush=True)
    a, b = scores['sf+maia2'], scores['sf']
    v, info = C.paired_delta(lambda i: auc_of(yte[i], a[i]),
                             lambda i: auc_of(yte[i], b[i]), gte, reps=REPS,
                             seed=92)
    out['delta'] = C.summarise(auc_of(yte, a) - auc_of(yte, b), v, info,
                               'context GBT sf+maia2 - sf')
    print('  context GBT delta %s' % C.fmt(out['delta']), flush=True)
    out['n_test_plies'] = int(len(yte))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--what', nargs='+',
                    default=['context', 'external', 'interchange'])
    args = ap.parse_args()
    t0 = time.time()
    d = load_examples(DD, 'all', verbose=False, suffix='_v2')
    print('loaded in %.0fs' % (time.time() - t0), flush=True)
    path = os.path.join(OD, 'R2_EXTRA_RESULTS.json')
    res = json.load(open(path)) if os.path.isfile(path) else {}
    for w in args.what:
        res[w] = {'context': context, 'external': external,
                  'interchange': interchange}[w](d)
        with open(path, 'w') as f:
            json.dump(res, f, indent=2, default=float)
        print('%s done [%.0fs]' % (w, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
