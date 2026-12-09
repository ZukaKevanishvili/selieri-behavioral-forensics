#!/usr/bin/env python3
"""
rerun_clean.py — retrain the confirmatory models on the clean feature stack,
and report each result beside the invalidated Maia-1 version it replaces.

WHY THESE MODELS WERE RETRAINED
-------------------------------
Every synthetic, matched-synthetic and hybrid result built on a feature set
containing Maia-1 is confounded, for two independent reasons:

  1. Structural label leak. When lc0 omits a move from VerboseMoveStats the
     whole Maia-1 block degenerates at once. In arms Maia-1 generated, that
     happens on 6.16% of injected plies and 0.00% of clean ones, so
     `maia1500_prob == 0` names the label outright. 26 of the 35 Maia-1
     columns carry it (audit_maia1_leak.py), including the nine
     maia<lv>_prob columns, which encode it as an exact 0.0 and therefore
     pass any missing-value check untouched.
  2. Generator/evaluator circularity. Maia-1 produced those synthetic humans.
     Asking it to score them measures self-recognition, not human likeness.

The clean stack is Stockfish + Maia-2 + Maia-3. Neither Maia-2 nor Maia-3
generated any game in this corpus, and both emit a full softmax over legal
moves, so neither has a degenerate "move not listed" state to exploit.

Nothing is regenerated or re-extracted: the v2 corpus already carries all three
clean channels.

  python rerun_clean.py --experiments all --seeds 3
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selieri_data import FEATURE_GROUPS, grouped_split, load_examples  # noqa: E402
from train_eval import predict, score_block, train  # noqa: E402

PRIMARY = 'clean'
INVALIDATED = 'sf+maia1'
DIAGNOSTIC = 'clean+maia1'


def sub(d, idx):
    """Subset every parallel array of an example dict."""
    return {k: (v if k == 'cols' else
                ([d['X'][i] for i in idx] if k == 'X' else
                 [d['y_move'][i] for i in idx] if k == 'y_move' else
                 np.array([v[i] for i in idx])))
            for k, v in d.items()}


def by_source(d, *sources):
    keep = [i for i, s in enumerate(d['source']) if s in sources]
    return sub(d, keep)


def fit_score(tr_d, te_d, mode, epochs, seeds, split_seed, full_test=False):
    """Train on tr_d, score te_d. Averages over model seeds.

    A single seed is a single draw, not an observation of an effect, so every
    number here is a mean over `seeds` initialisations with its spread shown.

    `full_test` scores the ENTIRE target set instead of its held-out split.
    That is right whenever the target shares no examples with the training
    corpus, and it matters for the sanctioned-account validation set: nothing
    in it is ever trained on, so splitting it discarded 85% of the scarcest and
    only real-world data in the study, and left test folds so small they
    collapsed to a single class and returned undefined AUC.

    It stays OFF for synthetic->real and hybrid->real, where the comparison
    against real->real is only fair if both are scored on the same held-out
    real split.
    """
    ti = grouped_split(tr_d['group'], seed=split_seed, stratify=tr_d['y_game'])
    same = tr_d is te_d
    if full_test and not same:
        ei = {'test': list(range(len(te_d['X'])))}
    else:
        ei = grouped_split(te_d['group'], seed=split_seed,
                           stratify=te_d['y_game']) if not same else ti
    aucs, blocks = [], []
    for s in range(seeds):
        m, sc = train(tr_d, ti['train'], ti['val'], mode=mode,
                      epochs=epochs, seed=s)
        scores, y, _, _ = predict(m, te_d, ei['test'], sc, mode=mode)
        b = score_block(y, scores)
        if b.get('auc') is not None and np.isfinite(b['auc']):
            aucs.append(b['auc'])
        blocks.append(b)
    if not aucs:
        return None
    return {'auc_mean': float(np.mean(aucs)), 'auc_sd': float(np.std(aucs)),
            'auc_all': aucs, 'n_seeds': len(aucs),
            'fpr_at_90': float(np.mean([b.get('fpr_at_90tpr', np.nan)
                                        for b in blocks])),
            'n_train': len(ti['train']), 'n_test': len(ei['test'])}


def domain_task(d, a_srcs, b_srcs):
    """Relabel two arms as classes 0/1 for a distinguishability test."""
    A, B = by_source(d, *a_srcs), by_source(d, *b_srcs)
    if not A['X'] or not B['X']:
        return None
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


def run_arm(arm, dd, suffix, args):
    """Every experiment for one feature set."""
    d = load_examples(dd, arm, verbose=False, suffix=suffix)
    out = {'n_cols': len(d['cols']), 'n_examples': len(d['X'])}
    E, S, sd = args.epochs, args.seeds, args.split_seed

    real = by_source(d, 'real')
    synth = by_source(d, 'synthetic')
    matched = by_source(d, 'synthetic_matched')
    hybrid = by_source(d, 'hybrid')
    val = by_source(d, 'validation')

    if 'synth_cheat' in args.experiments:
        out['synth_clean_vs_centaur'] = fit_score(synth, synth, args.mode, E, S, sd)
    if 'matched_domain' in args.experiments:
        t = domain_task(d, ('real',), ('synthetic_matched',))
        out['matched_vs_real_domain'] = fit_score(t, t, 'game', E, S, sd) if t else None
    if 'synth_transfer' in args.experiments:
        out['real_to_real'] = fit_score(real, real, args.mode, E, S, sd)
        out['synth_to_real'] = fit_score(synth, real, args.mode, E, S, sd)
    if 'hybrid_transfer' in args.experiments:
        out['hybrid_to_real'] = fit_score(hybrid, real, args.mode, E, S, sd)
    if 'validation' in args.experiments and val['X']:
        for name, src in (('synth_to_validation', synth),
                          ('hybrid_to_validation', hybrid)):
            out[name] = fit_score(src, val, 'game', E, S, sd, full_test=True)
    return out


def fmt(r):
    if not r:
        return '        n/a'
    return '%6.4f +-%.4f' % (r['auc_mean'], r['auc_sd'])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--suffix', default='_v2')
    ap.add_argument('--arms', nargs='+',
                    default=[PRIMARY, INVALIDATED, DIAGNOSTIC])
    ap.add_argument('--experiments', nargs='+',
                    default=['synth_cheat', 'matched_domain', 'synth_transfer',
                             'hybrid_transfer', 'validation'],
                    choices=['synth_cheat', 'matched_domain', 'synth_transfer',
                             'hybrid_transfer', 'validation', 'all'])
    ap.add_argument('--mode', default='move', choices=['move', 'game'])
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--out', default='../study_data/RESULTS_clean_v2.json')
    args = ap.parse_args()
    if 'all' in args.experiments:
        args.experiments = ['synth_cheat', 'matched_domain', 'synth_transfer',
                            'hybrid_transfer', 'validation']

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    res = {}
    for arm in args.arms:
        tag = {PRIMARY: 'PRIMARY (clean stack)',
               INVALIDATED: 'INVALIDATED (contains Maia-1)',
               DIAGNOSTIC: 'DIAGNOSTIC (clean + Maia-1)'}.get(arm, arm)
        print('=== %s  [%s]  %d columns'
              % (arm, tag, len(FEATURE_GROUPS[arm])), flush=True)
        res[arm] = run_arm(arm, dd, args.suffix, args)
        for k, v in res[arm].items():
            if isinstance(v, dict):
                print('    %-26s %s' % (k, fmt(v)), flush=True)
        print(flush=True)

    keys = [k for a in res for k, v in res[a].items() if isinstance(v, dict)]
    seen = []
    for k in keys:
        if k not in seen:
            seen.append(k)

    print()
    print('  %-26s %18s %18s %18s' % ('experiment', PRIMARY, INVALIDATED,
                                      DIAGNOSTIC))
    print('  ' + '-' * 84)
    for k in seen:
        row = '  %-26s' % k
        for a in (PRIMARY, INVALIDATED, DIAGNOSTIC):
            row += '%18s' % (fmt(res.get(a, {}).get(k))
                             if a in res else 'n/a')
        print(row)

    # The appendix number: how much of the old result was the artefact.
    print()
    print('  Artefact size (INVALIDATED minus PRIMARY): the portion of each old')
    print('  score attributable to the Maia-1 shortcut rather than to signal.')
    for k in seen:
        p = res.get(PRIMARY, {}).get(k)
        i = res.get(INVALIDATED, {}).get(k)
        if p and i:
            print('    %-26s %+.4f' % (k, i['auc_mean'] - p['auc_mean']))

    with open(args.out if os.path.isabs(args.out)
              else os.path.join(here, args.out), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print('\nwrote %s' % args.out)


if __name__ == '__main__':
    main()
