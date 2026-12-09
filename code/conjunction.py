#!/usr/bin/env python3
"""
conjunction.py — the cheater zone: ENGINE-LIKE and HUMAN-UNLIKE together.

The study's founding intuition is that strong players are hard to detect by
engine agreement alone, because their moves genuinely agree with the engine, so
the discriminating signal must be that an assisted move is *also* one a human
of that strength would not play. This tests the conjunction directly and
descriptively, on real human positions, with no model fitted.

  ENGINE-LIKE   the scored move is Stockfish's top choice at depth 20
  HUMAN-UNLIKE  the scored move's probability under the human model, read at
                the probe nearest the player's own rating, is below a threshold

Reported per rating band, with player-clustered intervals:

  * P(zone | injected) and P(zone | clean)
  * lift = the ratio of those two
  * odds ratio, which unlike lift is invariant to the base rate

Both Maia-2 and Maia-3 are used as the human model. Maia-1 is excluded: it has
a degenerate "move not listed" state with no principled imputation, and the
study's primary conclusions are specified to rest on Maia-2 and Maia-3.

The threshold is swept rather than tuned. A threshold chosen to maximise lift
would be fitted to the outcome, so a fixed grid is reported and the headline
uses the middle value.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from selieri_data import MAIA2_PROBES, MAIA3_PROBES, load_examples  # noqa: E402

THRESHOLDS = [0.05, 0.10, 0.20]
HEADLINE = 0.10


def build_frame(dd, suffix):
    """Per-ply raw features for the real arm, with player and band."""
    d = load_examples(dd, 'all', verbose=False, suffix=suffix)
    ci = {c: i for i, c in enumerate(d['cols'])}
    keep = [i for i, s in enumerate(d['source']) if s == 'real']

    sf_rank = ci['SF_D20_Rank']
    m2 = {lv: ci[f'maia2{lv}_prob'] for lv in MAIA2_PROBES}
    m3 = {lv: ci[f'maia3_{lv}_prob'] for lv in MAIA3_PROBES}

    rows = {k: [] for k in ('rank', 'p2', 'p3', 'label', 'player', 'band',
                            'elo', 'ply')}
    for i in keep:
        x, y = d['X'][i], d['y_move'][i]
        elo = d['elo'][i]
        if elo is None:
            continue
        # read each human model at the probe closest to this player's rating:
        # a move being improbable for a 1200 says nothing about a 2400
        c2 = m2[min(MAIA2_PROBES, key=lambda lv: abs(lv - elo))]
        c3 = m3[min(MAIA3_PROBES, key=lambda lv: abs(lv - elo))]
        n = len(y)
        rows['rank'].append(x[:, sf_rank])
        rows['p2'].append(x[:, c2])
        rows['p3'].append(x[:, c3])
        rows['label'].append(y)
        rows['player'].append(np.repeat(d['group'][i], n))
        rows['band'].append(np.repeat(d['band'][i], n))
        rows['elo'].append(np.repeat(elo, n))
        rows['ply'].append(np.arange(n))
    return {k: np.concatenate(v) for k, v in rows.items()}


def zone_stats(fr, prob_key, thr, mask=None):
    """-> callables for P(zone|inj), P(zone|clean), lift, odds ratio."""
    m = np.ones(len(fr['label']), bool) if mask is None else mask
    lab = fr['label'][m].astype(bool)
    zone = (fr['rank'][m] == 1) & (fr[prob_key][m] < thr)

    def rate_inj(i):
        z, l = zone[i], lab[i]
        return float(z[l].mean()) if l.sum() else float('nan')

    def rate_cln(i):
        z, l = zone[i], lab[i]
        return float(z[~l].mean()) if (~l).sum() else float('nan')

    def lift(i):
        a, b = rate_inj(i), rate_cln(i)
        return a / b if (np.isfinite(a) and np.isfinite(b) and b > 0) \
            else float('nan')

    def odds(i):
        z, l = zone[i], lab[i]
        a = float((z & l).sum())
        b = float((~z & l).sum())
        c = float((z & ~l).sum())
        dd = float((~z & ~l).sum())
        if min(b, c) == 0 or (a == 0 and dd == 0):
            return float('nan')
        # Haldane-Anscombe correction: without it a resample containing no
        # in-zone clean moves sends the odds ratio to infinity and the whole
        # replicate is discarded, which biases the interval
        return ((a + 0.5) * (dd + 0.5)) / ((b + 0.5) * (c + 0.5))

    return rate_inj, rate_cln, lift, odds, fr['player'][m]


def run(fr, prob_key, thr, reps, bands, seed=11):
    out = {}
    allidx = np.arange(len(fr['label']))
    for label, mask in [('pooled', None)] + [(b, fr['band'] == b) for b in bands]:
        ri, rc, lf, od, clus = zone_stats(fr, prob_key, thr, mask)
        n = len(clus)
        if n < 50:
            continue
        idx0 = np.arange(n)
        row = {}
        for name, fn, s in (('p_inj', ri, 1), ('p_clean', rc, 2),
                            ('lift', lf, 3), ('odds_ratio', od, 4)):
            v, info = C.bootstrap(fn, clus, reps=reps, seed=seed + s)
            row[name] = C.summarise(fn(idx0), v, info, f'{name}@{label}')
        row['n_moves'] = int(n)
        row['n_injected'] = int(fr['label'][allidx if mask is None
                                            else mask].sum())
        out[label] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--suffix', default='_v2')
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--out', default='../study_data/FINAL_conjunction.json')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    fr = build_frame(dd, args.suffix)
    bands = sorted({b for b in fr['band'] if b != 'unknown'},
                   key=lambda b: int(b.split('-')[0]))
    print('  %d real plies, %d injected, %d players, bands %s'
          % (len(fr['label']), int(fr['label'].sum()),
             len(set(fr['player'])), bands), flush=True)
    print('  ENGINE-LIKE = Stockfish depth-20 top-1;  '
          'HUMAN-UNLIKE = p(move) < threshold at the probe nearest the '
          'player rating\n', flush=True)

    res = {'thresholds': THRESHOLDS, 'headline_threshold': HEADLINE,
           'bands': bands}
    for model, key in (('maia2', 'p2'), ('maia3', 'p3')):
        res[model] = {}
        for thr in THRESHOLDS:
            res[model][str(thr)] = run(fr, key, thr, args.reps, bands)
        print('### %s' % model, flush=True)
        r = res[model][str(HEADLINE)]
        print('  threshold %.2f' % HEADLINE)
        print('  %-12s %9s %9s %24s %24s'
              % ('band', 'n', 'inj', 'lift [95% CI]', 'odds ratio [95% CI]'))
        for label in ['pooled'] + bands:
            if label not in r:
                continue
            row = r[label]
            print('  %-12s %9d %9d %24s %24s'
                  % (label, row['n_moves'], row['n_injected'],
                     '%.2fx [%.2f, %.2f]' % (row['lift']['point'],
                                             row['lift']['ci_lo'],
                                             row['lift']['ci_hi']),
                     '%.2f [%.2f, %.2f]' % (row['odds_ratio']['point'],
                                            row['odds_ratio']['ci_lo'],
                                            row['odds_ratio']['ci_hi'])),
                  flush=True)
        print('  threshold sensitivity (pooled lift): ' + ', '.join(
            '%.2f -> %.2fx' % (t, res[model][str(t)]['pooled']['lift']['point'])
            for t in THRESHOLDS), flush=True)
        print(flush=True)

    with open(args.out if os.path.isabs(args.out)
              else os.path.join(here, args.out), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print('  wrote %s' % args.out)


if __name__ == '__main__':
    main()
