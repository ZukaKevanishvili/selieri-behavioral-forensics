#!/usr/bin/env python3
"""
final_q1q3.py — the confirmatory real-human move-level analysis.

Q1  Does human-likeness information improve move-level detection of engine
    assistance on real human positions?
Q3  Are engine optimality and human-likeness complementary, and does their
    balance shift with player strength?

Both are answered on REAL human games only. Each ply is one example: the label
says whether the move scored at that ply was the player's actual move or the
matched counterfactual engine move. The 1900-2600 band is genuine human play
and is unaffected by the Maia-1 generator-support ceiling.

Design decisions that the results depend on:

  * Maia-1 is excluded from every primary stack. On the real arm its
    missingness is weaker and points the other way (1.59% injected vs 2.24%
    clean) than in generated arms, so it is not the same hazard here — but it
    is still a degenerate-value channel with no principled imputation, and the
    study's primary conclusions are specified to rest on Maia-2 and Maia-3.
  * Splits are grouped by player and every fold's class balance is asserted,
    not assumed. A prior version silently produced test folds with 15 positive
    examples out of 294.
  * All uncertainty is player-clustered bootstrap. Model seeds average out
    optimiser noise and never enter an interval.
  * Comparisons between feature stacks are PAIRED on the same resamples, since
    both stacks score the same players.

  python final_q1q3.py --reps 2000 --seeds 3
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from selieri_data import FEATURE_GROUPS, grouped_split, load_examples  # noqa: E402
from train_eval import batches, fit_scaler, fpr_at_tpr, train  # noqa: E402

STACKS = ['sf', 'maia2', 'maia3', 'sf+maia2', 'sf+maia3', 'clean']
BASELINE = 'sf'


# ------------------------------------------------------------------ plumbing

def real_subset(d):
    keep = [i for i, s in enumerate(d['source']) if s == 'real']
    return {k: (v if k == 'cols' else
                ([d['X'][i] for i in keep] if k == 'X' else
                 [d['y_move'][i] for i in keep] if k == 'y_move' else
                 np.array([v[i] for i in keep])))
            for k, v in d.items()}


def slice_cols(d, stack):
    """View of the example dict restricted to one feature stack's columns."""
    ci = {c: i for i, c in enumerate(d['cols'])}
    cols = FEATURE_GROUPS[stack]
    missing = [c for c in cols if c not in ci]
    if missing:
        raise SystemExit(f'{stack}: missing columns {missing[:4]}')
    sel = np.array([ci[c] for c in cols], dtype=int)
    out = dict(d)
    out['X'] = [x[:, sel] for x in d['X']]
    out['cols'] = cols
    return out


def assert_folds_ok(d, idx, label=''):
    """Every fold must hold both classes. Never assume it."""
    for part in ('train', 'val', 'test'):
        y = d['y_game'][idx[part]]
        n1 = int(y.sum())
        if len(y) == 0 or n1 == 0 or n1 == len(y):
            raise SystemExit(f'{label}: fold "{part}" is single-class '
                             f'({n1}/{len(y)})')
    tr = set(d['group'][idx['train']])
    te = set(d['group'][idx['test']])
    leak = tr & te
    if leak:
        raise SystemExit(f'{label}: {len(leak)} players in BOTH train and test')
    return {part: {'n': int(len(idx[part])),
                   'pos': int(d['y_game'][idx[part]].sum()),
                   'pos_frac': float(d['y_game'][idx[part]].mean())}
            for part in ('train', 'val', 'test')}


def move_scores(model, d, idx, scaler):
    """Per-ply scores with the metadata needed to cluster and slice them."""
    model.eval()
    sc, lab, grp, band, ply, elo, site = [], [], [], [], [], [], []
    side_of = []
    with torch.no_grad():
        for x, lens, ym, _y, sel in batches(d, idx, scaler, shuffle=False):
            logits, _ = model(x, lens)
            p = torch.sigmoid(logits)
            for k in range(len(sel)):
                L = int(lens[k].item())
                ex = sel[k]
                side_of.extend([d['side'][ex]] * L)
                sc.extend(p[k, :L].tolist())
                lab.extend(ym[k, :L].tolist())
                grp.extend([d['group'][ex]] * L)
                band.extend([d['band'][ex]] * L)
                elo.extend([d['elo'][ex]] * L)
                site.extend([d['site'][ex]] * L)
                ply.extend(range(L))
    return {'score': np.array(sc), 'label': np.array(lab),
            'player': np.array(grp), 'band': np.array(band),
            'ply': np.array(ply), 'elo': np.array(elo),
            'site': np.array(site), 'side': np.array(side_of)}


def fit_stack(d, stack, idx, epochs, seeds):
    """Train `seeds` models, return mean per-ply score (seeds = stability)."""
    ds = slice_cols(d, stack)
    frames = []
    for s in range(seeds):
        m, sc = train(ds, idx['train'], idx['val'], mode='move',
                      epochs=epochs, seed=s)
        frames.append(move_scores(m, ds, idx['test'], sc))
    base = frames[0]
    base['score'] = np.mean([f['score'] for f in frames], axis=0)
    base['score_sd'] = np.std([f['score'] for f in frames], axis=0).mean()
    return base


# ------------------------------------------------------------------ metrics

def auc_of(y, s):
    if len(y) < 10 or y.sum() == 0 or (1 - y).sum() == 0:
        return float('nan')
    return float(roc_auc_score(y, s))


def auc_stat(frame, mask=None):
    y = frame['label'] if mask is None else frame['label'][mask]
    s = frame['score'] if mask is None else frame['score'][mask]

    def f(idx):
        return auc_of(y[idx], s[idx])
    return f, (frame['player'] if mask is None else frame['player'][mask])


def summarise_auc(frame, mask, reps, seed, name):
    f, clus = auc_stat(frame, mask)
    if len(clus) < 10:
        return None
    point = f(np.arange(len(clus)))
    vals, info = C.bootstrap(f, clus, reps=reps, seed=seed)
    out = C.summarise(point, vals, info, name)
    out['p'] = float('nan')          # AUC vs 0 is not a meaningful test
    y = frame['label'] if mask is None else frame['label'][mask]
    s = frame['score'] if mask is None else frame['score'][mask]
    out['n_moves'] = int(len(y))
    out['n_injected'] = int(y.sum())
    out['fpr@90'] = float(fpr_at_tpr(y, s, 0.90))
    out['fpr@95'] = float(fpr_at_tpr(y, s, 0.95))
    return out


def summarise_delta(fa, fb, mask, reps, seed, name):
    """Paired AUC difference between two stacks on identical resamples."""
    ya = fa['label'] if mask is None else fa['label'][mask]
    sa = fa['score'] if mask is None else fa['score'][mask]
    sb = fb['score'] if mask is None else fb['score'][mask]
    clus = fa['player'] if mask is None else fa['player'][mask]
    if len(clus) < 10:
        return None
    point = auc_of(ya, sa) - auc_of(ya, sb)
    v, info = C.paired_delta(lambda i: auc_of(ya[i], sa[i]),
                             lambda i: auc_of(ya[i], sb[i]),
                             clus, reps=reps, seed=seed)
    return C.summarise(point, v, info, name)


# ------------------------------------------------------------------ Q3 parts

def band_order(bands):
    return sorted({b for b in bands if b != 'unknown'},
                  key=lambda b: int(b.split('-')[0]))


def trend_stat(frame, bands, mask=None):
    """Slope of per-band AUC against band midpoint, in AUC per 1000 Elo.

    A slope is the right summary here rather than comparing the two end bands:
    it uses every band and is far less sensitive to which band happens to be
    smallest.
    """
    lab = frame['label'] if mask is None else frame['label'][mask]
    sco = frame['score'] if mask is None else frame['score'][mask]
    bnd = frame['band'] if mask is None else frame['band'][mask]
    mids = {b: (int(b.split('-')[0]) + int(b.split('-')[1])) / 2.0
            for b in bands}

    def f(idx):
        xs, ys = [], []
        for b in bands:
            m = bnd[idx] == b
            if m.sum() < 30:
                continue
            a = auc_of(lab[idx][m], sco[idx][m])
            if np.isfinite(a):
                xs.append(mids[b])
                ys.append(a)
        if len(xs) < 3:
            return float('nan')
        return float(np.polyfit(np.array(xs) / 1000.0, ys, 1)[0])
    return f


def crossover_stat(f_sf, f_hum, bands, mask=None):
    """Slope of (human-likeness AUC - Stockfish AUC) against band midpoint.

    Positive slope = the relative value of human-likeness grows with rating,
    which is the study's central hypothesis. A crossover additionally requires
    the difference to change sign inside the observed range.
    """
    lab = f_sf['label'] if mask is None else f_sf['label'][mask]
    s_sf = f_sf['score'] if mask is None else f_sf['score'][mask]
    s_hu = f_hum['score'] if mask is None else f_hum['score'][mask]
    bnd = f_sf['band'] if mask is None else f_sf['band'][mask]
    mids = {b: (int(b.split('-')[0]) + int(b.split('-')[1])) / 2.0
            for b in bands}

    def f(idx):
        xs, ys = [], []
        for b in bands:
            m = bnd[idx] == b
            if m.sum() < 30:
                continue
            a1 = auc_of(lab[idx][m], s_hu[idx][m])
            a0 = auc_of(lab[idx][m], s_sf[idx][m])
            if np.isfinite(a1) and np.isfinite(a0):
                xs.append(mids[b])
                ys.append(a1 - a0)
        if len(xs) < 3:
            return float('nan')
        return float(np.polyfit(np.array(xs) / 1000.0, ys, 1)[0])
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--suffix', default='_v2')
    ap.add_argument('--stacks', nargs='+', default=STACKS)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--out', default='../study_data/FINAL_q1q3.json')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    print('  loading real arm (v2)...', flush=True)
    d = real_subset(load_examples(dd, 'all', verbose=False, suffix=args.suffix))
    print('  %d (game, side) examples, %d players'
          % (len(d['X']), len(set(d['group']))), flush=True)

    idx = grouped_split(d['group'], seed=args.split_seed, stratify=d['y_game'])
    folds = assert_folds_ok(d, idx, 'real arm')
    for part, f in folds.items():
        print('    %-6s n=%4d  cheat-side=%4d (%.1f%%)'
              % (part, f['n'], f['pos'], 100 * f['pos_frac']))
    print('    no player appears in both train and test', flush=True)

    frames = {}
    for st in args.stacks:
        print('  training %-10s (%d cols, %d seeds)...'
              % (st, len(FEATURE_GROUPS[st]), args.seeds), flush=True)
        frames[st] = fit_stack(d, st, idx, args.epochs, args.seeds)

    fr0 = frames[args.stacks[0]]
    bands = band_order(fr0['band'])
    res = {'folds': folds, 'bands': bands,
           'n_test_moves': int(len(fr0['label'])),
           'n_test_injected': int(fr0['label'].sum()),
           'n_test_players': int(len(set(fr0['player'])))}
    print('\n  test set: %d plies, %d injected, %d players'
          % (res['n_test_moves'], res['n_test_injected'],
             res['n_test_players']), flush=True)

    # ---------------------------------------------------------------- Q1
    print('\n### Q1  move-level AUC on real human positions'
          '  (player-clustered 95% CI)\n', flush=True)
    res['q1'] = {}
    for st in args.stacks:
        s = summarise_auc(frames[st], None, args.reps, 1, st)
        res['q1'][st] = s
        print('  %-10s %s  FPR@90=%.3f'
              % (st, C.fmt(s), s['fpr@90']), flush=True)

    print('\n  paired deltas vs %s:' % BASELINE, flush=True)
    res['q1_delta_vs_sf'] = {}
    for st in args.stacks:
        if st == BASELINE:
            continue
        s = summarise_delta(frames[st], frames[BASELINE], None,
                            args.reps, 2, f'{st} - {BASELINE}')
        res['q1_delta_vs_sf'][st] = s
        print('  %-10s %s' % (st, C.fmt(s)), flush=True)

    single = [s for s in ('sf', 'maia2', 'maia3') if s in frames]
    best_single = max(single, key=lambda s: res['q1'][s]['point'])
    res['best_single_channel'] = best_single
    print('\n  best single channel = %s; paired deltas vs it:' % best_single,
          flush=True)
    res['q1_delta_vs_best_single'] = {}
    for st in args.stacks:
        if st == best_single:
            continue
        s = summarise_delta(frames[st], frames[best_single], None,
                            args.reps, 3, f'{st} - {best_single}')
        res['q1_delta_vs_best_single'][st] = s
        print('  %-10s %s' % (st, C.fmt(s)), flush=True)

    # ------------------------------------------------------------ per band
    print('\n### Q1  per Elo band\n', flush=True)
    res['q1_by_band'] = {}
    hdr = '  %-12s' % 'band' + ''.join('%26s' % s for s in args.stacks)
    print(hdr)
    for b in bands:
        m = fr0['band'] == b
        row = '  %-12s' % b
        res['q1_by_band'][b] = {}
        for st in args.stacks:
            s = summarise_auc(frames[st], m, args.reps, 4, f'{st}@{b}')
            res['q1_by_band'][b][st] = s
            row += '%26s' % (('%.4f [%.3f,%.3f]'
                              % (s['point'], s['ci_lo'], s['ci_hi']))
                             if s else 'n/a')
        print(row, flush=True)

    # ---------------------------------------------------------------- Q3
    print('\n### Q3  does discrimination shift with rating?'
          '  (slope in AUC per 1000 Elo)\n', flush=True)
    res['q3_trends'] = {}
    for st in args.stacks:
        f = trend_stat(frames[st], bands)
        point = f(np.arange(len(frames[st]['label'])))
        v, info = C.bootstrap(f, frames[st]['player'], reps=args.reps, seed=5)
        s = C.summarise(point, v, info, f'trend[{st}]')
        res['q3_trends'][st] = s
        print('  %-10s %s' % (st, C.fmt(s)), flush=True)

    print('\n  relative advantage of human-likeness over Stockfish:', flush=True)
    res['q3_crossover'] = {}
    for st in ('maia2', 'maia3', 'sf+maia2', 'sf+maia3', 'clean'):
        if st not in frames or BASELINE not in frames:
            continue
        f = crossover_stat(frames[BASELINE], frames[st], bands)
        point = f(np.arange(len(frames[st]['label'])))
        v, info = C.bootstrap(f, frames[st]['player'], reps=args.reps, seed=6)
        s = C.summarise(point, v, info, f'crossover[{st}]')
        res['q3_crossover'][st] = s
        print('  %-10s %s' % (st, C.fmt(s)), flush=True)

    with open(args.out if os.path.isabs(args.out)
              else os.path.join(here, args.out), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print('\n  wrote %s' % args.out)

    np.savez_compressed(
        os.path.join(dd, 'FINAL_q1q3_frames.npz'),
        **{f'{st}__{k}': v for st in args.stacks
           for k, v in frames[st].items() if k != 'score_sd'})
    print('  wrote move-level frames for downstream analyses')


if __name__ == '__main__':
    main()
