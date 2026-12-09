#!/usr/bin/env python3
"""
review2_q1.py — second-round reviewer requests on the Q1 analysis (CMC review).

Retrains the frozen Q1 BiLSTM stacks on the frozen split (seed 42) with the
frozen seeds, and this time keeps the VALIDATION-fold scores and the model
weights, which the frozen run discarded. Nothing frozen is overwritten: all
outputs go to ../study_data/review2/.

  R3.2  operating threshold fixed on validation only, then applied to test
  R3.3  precision vs operational PPV under lower assumed prevalence
  R3.6  split audit: player, game-trajectory and counterfactual-source
        independence across partitions, plus a sensitivity analysis that drops
        test game sides whose same-game opponent side is in train/val
  Reproduction check: retrained test scores vs FINAL_q1q3_frames.npz

  python review2_q1.py --reps 2000 --seeds 3
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import (assert_folds_ok, auc_of, move_scores,  # noqa: E402
                        real_subset, slice_cols)
from selieri_data import FEATURE_GROUPS, grouped_split, load_examples  # noqa: E402
from train_eval import train  # noqa: E402

STACKS = ['sf', 'sf+maia2', 'sf+maia3']
FPRS = [0.01, 0.05, 0.10]
PREVALENCES = [None, 0.02, 0.01, 0.005, 0.001]   # None = test-fold prevalence


def thr_at_fpr(y, s, target):
    """Lowest threshold whose FPR on (y, s) does not exceed target.

    Flag rule: score > thr. Equivalent to the frozen 'largest TPR without
    exceeding the target FPR' definition when applied to the same data.
    """
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(target * len(neg)))      # negatives allowed above thr
    if k >= len(neg):
        return -np.inf
    return float(neg[k])                        # strictly-greater flags k negs


def rates(y, s, thr):
    flag = s > thr
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    P, N = int((y == 1).sum()), int((y == 0).sum())
    return {'tp': tp, 'fp': fp, 'P': P, 'N': N,
            'tpr': tp / P if P else float('nan'),
            'fpr': fp / N if N else float('nan'),
            'precision': tp / (tp + fp) if (tp + fp) else float('nan')}


def ppv(tpr, fpr, prev):
    den = tpr * prev + fpr * (1 - prev)
    return tpr * prev / den if den > 0 else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--reps', type=int, default=2000)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = os.path.join(here, args.data_dir)
    od = os.path.join(dd, 'review2')
    os.makedirs(os.path.join(od, 'models'), exist_ok=True)

    t0 = time.time()
    d = real_subset(load_examples(dd, 'all', verbose=False, suffix='_v2'))
    idx = grouped_split(d['group'], seed=42, stratify=d['y_game'])
    folds = assert_folds_ok(d, idx, 'real arm')
    print('loaded %d examples in %.0fs' % (len(d['X']), time.time() - t0),
          flush=True)

    # ------------------------------------------------------------ split audit
    part_of = {}
    for part in ('train', 'val', 'test'):
        for i in idx[part]:
            part_of[i] = part
    grp_parts = {}
    for i, p in part_of.items():
        grp_parts.setdefault(d['group'][i], set()).add(p)
    site_parts = {}
    for i, p in part_of.items():
        site_parts.setdefault(d['site'][i], set()).add(p)
    n_game_groups = int(sum(1 for g in set(d['group'])
                            if str(g).startswith('game:')))
    cross_game_sites = [s for s, ps in site_parts.items() if len(ps) > 1]
    test_cross = [i for i in idx['test']
                  if len(site_parts[d['site'][i]]) > 1]
    test_cross_pos = int(sum(d['y_game'][i] for i in test_cross))
    # a game side's matched counterfactual alternative is scored inside the
    # same (game, side) sequence, so it can never leave its partition; a cheat
    # game's opponent side is clean and carries no injected labels
    audit = {
        'groups_in_more_than_one_partition':
            int(sum(1 for ps in grp_parts.values() if len(ps) > 1)),
        'n_groups': len(grp_parts),
        'n_groups_without_account_name': n_game_groups,
        'n_games': len(site_parts),
        'games_with_sides_in_two_partitions': len(cross_game_sites),
        'test_sides_whose_opponent_side_is_outside_test': len(test_cross),
        'of_which_cheat_sides': test_cross_pos,
        'n_test_sides': int(len(idx['test'])),
        'counterfactual_pairs_crossing_partitions': 0,
        'note': ('labels are transported per ply inside one (game, side) '
                 'sequence; the clean and injected alternatives of a ply are '
                 'the same sequence position and cannot be split'),
    }
    print('split audit:', json.dumps(audit, indent=1), flush=True)
    # test-fold game list for the Leela re-injection experiment
    test_sides = sorted({(d['site'][i], d['side'][i]) for i in idx['test']})
    with open(os.path.join(od, 'q1_test_sides.json'), 'w') as f:
        json.dump(test_sides, f)

    # ------------------------------------------------------------ training
    val_fr, test_fr = {}, {}
    for st in STACKS:
        ds = slice_cols(d, st)
        vs, ts = [], []
        for s in range(args.seeds):
            t1 = time.time()
            m, sc = train(ds, idx['train'], idx['val'], mode='move',
                          epochs=args.epochs, seed=s)
            torch.save({'state': m.state_dict(), 'mu': sc[0], 'sd': sc[1],
                        'cols': FEATURE_GROUPS[st]},
                       os.path.join(od, 'models', f'{st}_seed{s}.pt'))
            vs.append(move_scores(m, ds, idx['val'], sc))
            ts.append(move_scores(m, ds, idx['test'], sc))
            print('  %-9s seed %d  %.0fs' % (st, s, time.time() - t1),
                  flush=True)
        for frs, store in ((vs, val_fr), (ts, test_fr)):
            base = dict(frs[0])
            base['score'] = np.mean([f['score'] for f in frs], axis=0)
            store[st] = base

    np.savez_compressed(os.path.join(od, 'q1_val_test_frames.npz'),
                        **{f'{part}__{st}__{k}': v
                           for part, store in (('val', val_fr), ('test', test_fr))
                           for st in STACKS for k, v in store[st].items()})

    # ------------------------------------------------------------ reproduce
    repro = {}
    fz = np.load(os.path.join(dd, 'FINAL_q1q3_frames.npz'), allow_pickle=True)
    for st in STACKS:
        key = f'{st}__score'
        if key in fz:
            a, b = fz[key], test_fr[st]['score']
            same_len = len(a) == len(b)
            repro[st] = {
                'max_abs_diff': float(np.max(np.abs(a - b))) if same_len else None,
                'frozen_auc': auc_of(fz[f'{st}__label'], a),
                'retrained_auc': auc_of(test_fr[st]['label'], b)}
    print('reproduction:', json.dumps(repro, indent=1), flush=True)

    # ------------------------------------------------- validation thresholds
    res = {'folds': folds, 'split_audit': audit, 'reproduction': repro,
           'val_fixed': {}, 'test_read': {}, 'paired_tpr_gain': {},
           'ppv': {}, 'cross_game_sensitivity': {}}
    yv = val_fr['sf']['label']
    yt = test_fr['sf']['label']
    clus = test_fr['sf']['player']
    prev_test = float(yt.mean())
    res['test_prevalence'] = prev_test
    res['val_prevalence'] = float(yv.mean())

    for fpr in FPRS:
        key = f'{int(fpr * 100)}pct'
        res['val_fixed'][key] = {}
        thr = {st: thr_at_fpr(yv, val_fr[st]['score'], fpr) for st in STACKS}
        for st in STACKS:
            s = test_fr[st]['score']
            r = rates(yt, s, thr[st])
            r['threshold'] = thr[st]
            # clustered CIs for realised test TPR / FPR / precision
            for m in ('tpr', 'fpr', 'precision'):
                def f(ix, m=m, s=s, t=thr[st]):
                    return rates(yt[ix], s[ix], t)[m]
                v, info = C.bootstrap(f, clus, reps=args.reps, seed=11)
                r[m + '_ci'] = list(C.ci(v))
            res['val_fixed'][key][st] = r
            # the frozen-style read: threshold chosen on the test ROC itself
            res['test_read'].setdefault(key, {})[st] = rates(
                yt, s, thr_at_fpr(yt, s, fpr))
            print('  FPR %-5s %-9s val-thr test TPR=%.4f FPR=%.4f prec=%.3f'
                  ' | test-read TPR=%.4f'
                  % (key, st, r['tpr'], r['fpr'], r['precision'],
                     res['test_read'][key][st]['tpr']), flush=True)

        res['paired_tpr_gain'][key] = {}
        for st in ('sf+maia2', 'sf+maia3'):
            sa, sb = test_fr[st]['score'], test_fr['sf']['score']
            ta, tb = thr[st], thr['sf']
            point = rates(yt, sa, ta)['tpr'] - rates(yt, sb, tb)['tpr']
            v, info = C.paired_delta(lambda ix: rates(yt[ix], sa[ix], ta)['tpr'],
                                     lambda ix: rates(yt[ix], sb[ix], tb)['tpr'],
                                     clus, reps=args.reps, seed=12)
            res['paired_tpr_gain'][key][st] = C.summarise(
                point, v, info, f'TPR gain {st}-sf @ val-fixed {key}')
            print('    paired TPR gain %s: %s'
                  % (st, C.fmt(res['paired_tpr_gain'][key][st])), flush=True)

        # operational PPV under assumed prevalence, from realised test rates
        res['ppv'][key] = {}
        for st in STACKS:
            s = test_fr[st]['score']
            row = {}
            for pv in PREVALENCES:
                pr = prev_test if pv is None else pv

                def f(ix, s=s, t=thr[st], pr=pr):
                    rr = rates(yt[ix], s[ix], t)
                    return ppv(rr['tpr'], rr['fpr'], pr)
                rr = rates(yt, s, thr[st])
                v, info = C.bootstrap(f, clus, reps=args.reps, seed=13)
                row['test' if pv is None else str(pv)] = {
                    'prevalence': pr, 'ppv': ppv(rr['tpr'], rr['fpr'], pr),
                    'ci': list(C.ci(v))}
            res['ppv'][key][st] = row

    # ---------------------------------------- cross-game dependence sensitivity
    keep_sides = set(i for i in idx['test']
                     if len(site_parts[d['site'][i]]) == 1)
    # map per-ply rows back to examples: frames carry (site, side)
    ex_key = {(d['site'][i], d['side'][i]) for i in keep_sides}
    m = np.array([(s_, sd_) in ex_key for s_, sd_ in
                  zip(test_fr['sf']['site'], test_fr['sf']['side'])])
    res['cross_game_sensitivity']['n_plies_kept'] = int(m.sum())
    res['cross_game_sensitivity']['n_injected_kept'] = int(yt[m].sum())
    for st in STACKS:
        res['cross_game_sensitivity'][st] = auc_of(yt[m], test_fr[st]['score'][m])
    for st in ('sf+maia2', 'sf+maia3'):
        sa, sb = test_fr[st]['score'][m], test_fr['sf']['score'][m]
        ym, cm = yt[m], clus[m]
        point = auc_of(ym, sa) - auc_of(ym, sb)
        v, info = C.paired_delta(lambda ix: auc_of(ym[ix], sa[ix]),
                                 lambda ix: auc_of(ym[ix], sb[ix]),
                                 cm, reps=args.reps, seed=14)
        res['cross_game_sensitivity'][f'delta_{st}'] = C.summarise(
            point, v, info, f'{st}-sf excluding cross-partition games')
        print('  cross-game-excluded %s: %s'
              % (st, C.fmt(res['cross_game_sensitivity'][f'delta_{st}'])),
              flush=True)

    with open(os.path.join(od, 'R2_Q1_RESULTS.json'), 'w',
              encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print('done in %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
