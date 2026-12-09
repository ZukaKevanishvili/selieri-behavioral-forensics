#!/usr/bin/env python3
"""
robustness.py — do the Q1/Q3 conclusions survive obvious alternative choices?

Five cheap checks, run automatically:

  1. OPENING          drop the first 10 plies. Opening moves are largely book,
                      so an injected engine move there is nearly indistinguish-
                      able from a prepared human one, and their presence could
                      either inflate or deflate the result.
  2. TIME PRESSURE    drop moves played with under 30 s on the clock. Clocks are
                      used only as a FILTER, never as a feature — synthetic
                      clock usage would separate synthetic from real rather than
                      cheat from clean, which is why timing channels are absent
                      from the feature set. Filtering the real arm's own clocks
                      raises no such problem.
  3. BAND DEFINITION  re-cut the rating axis with different edges. A trend that
                      exists only under one arbitrary banding is not a trend.
  4. SPLIT SEED       refit under several player-grouped splits. Tests whether a
                      conclusion rides on which players landed in the test set.
  5. FOLD INTEGRITY   assert class balance and player disjointness everywhere.

Filters 1-3 are applied to the TEST set of an already-fitted model, which is
the stated question: do the conclusions hold on this subset of moves. Filter 4
refits from scratch, because that is the only way to vary a split.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import (assert_folds_ok, auc_of, band_order, crossover_stat,
                        fit_stack, real_subset, summarise_auc,
                        summarise_delta, trend_stat)  # noqa: E402
from selieri_data import grouped_split, load_examples  # noqa: E402

# sf+maia2 is included because it is the stack the Q1 headline claim is made
# on. A robustness suite that checks only `clean` leaves the actual claim
# unchecked, which was true of the first run of this file.
STACKS = ['sf', 'maia2', 'maia3', 'clean', 'sf+maia2']
BASELINE = 'sf'

# Alternative rating cuts. The primary banding is five 300-point bands; these
# are a coarser three-band cut and a shifted five-band cut.
ALT_BANDS = {
    'coarse3': [(1000, 1500), (1500, 2000), (2000, 2600)],
    'shifted': [(1000, 1250), (1250, 1550), (1550, 1850),
                (1850, 2150), (2150, 2600)],
}


def rebin(elo, edges):
    out = []
    for e in elo:
        lab = 'unknown'
        for lo, hi in edges:
            if e is not None and lo <= e < hi:
                lab = f'{lo}-{hi}'
                break
        out.append(lab)
    return np.array(out)


def clock_mask(frame, clocks, min_secs):
    """True where the ply's remaining clock is at or above min_secs.

    The frame's `ply` counts moves BY ONE SIDE (examples are (game, side)),
    while the clock index is keyed by full-game ply. White's k-th move is
    game ply 2k and Black's is 2k+1; looking up `ply` directly reads another
    player's clock and drops the wrong moves — it dropped 12 of 10,695 where
    ~2.3% was expected.

    A ply with no clock entry is KEPT: dropping it would shrink the sample for
    a reason unrelated to time pressure.
    """
    keep = np.ones(len(frame['label']), bool)
    for i, (site, ply, side) in enumerate(zip(frame['site'], frame['ply'],
                                              frame['side'])):
        arr = clocks.get(str(site))
        if not arr:
            continue
        g = 2 * int(ply) + (0 if str(side) == 'W' else 1)
        if g >= len(arr):
            continue
        v = arr[g]
        if v is not None and v < min_secs:
            keep[i] = False
    return keep


def q1q3_block(frames, bands, mask, reps, tag):
    """AUC per stack, delta vs Stockfish, and both Q3 slopes under one mask."""
    out = {'tag': tag, 'auc': {}, 'delta_vs_sf': {}, 'trend': {},
           'crossover': {}}
    n = int(mask.sum()) if mask is not None else len(frames[BASELINE]['label'])
    out['n_moves'] = n
    for st in frames:
        out['auc'][st] = summarise_auc(frames[st], mask, reps, 21, st)
        if st != BASELINE:
            out['delta_vs_sf'][st] = summarise_delta(
                frames[st], frames[BASELINE], mask, reps, 22, st)
    for st in frames:
        f = trend_stat(frames[st], bands, mask)
        idx0 = np.arange(n)
        v, info = C.bootstrap(f, (frames[st]['player'] if mask is None
                                  else frames[st]['player'][mask]),
                              reps=reps, seed=23)
        out['trend'][st] = C.summarise(f(idx0), v, info, f'trend[{st}]')
    for st in frames:
        if st == BASELINE:
            continue
        f = crossover_stat(frames[BASELINE], frames[st], bands, mask)
        idx0 = np.arange(n)
        v, info = C.bootstrap(f, (frames[st]['player'] if mask is None
                                  else frames[st]['player'][mask]),
                              reps=reps, seed=24)
        out['crossover'][st] = C.summarise(f(idx0), v, info, f'cross[{st}]')
    return out


def show(block):
    print('  [%s]  n=%d moves' % (block['tag'], block['n_moves']))
    for st, s in block['auc'].items():
        d = block['delta_vs_sf'].get(st)
        print('    %-8s AUC %s%s'
              % (st, C.fmt(s), ('   delta vs sf ' + C.fmt(d)) if d else ''))
    for st, s in block['trend'].items():
        print('    %-8s trend %s' % (st, C.fmt(s)))
    for st, s in block['crossover'].items():
        print('    %-8s crossover %s' % (st, C.fmt(s)))
    print(flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--suffix', default='_v2')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--reps', type=int, default=1000)
    ap.add_argument('--split-seeds', nargs='+', type=int, default=[42, 7, 2024])
    ap.add_argument('--min-clock', type=float, default=30.0)
    ap.add_argument('--drop-plies', type=int, default=10)
    ap.add_argument('--out', default='../study_data/FINAL_robustness.json')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    d = real_subset(load_examples(dd, 'all', verbose=False, suffix=args.suffix))
    clocks = {}
    cp = os.path.join(dd, 'clocks_real.json')
    if os.path.isfile(cp):
        clocks = json.load(open(cp, encoding='utf-8'))
    print('  real arm: %d examples, %d players; clock index %d games'
          % (len(d['X']), len(set(d['group'])), len(clocks)), flush=True)

    res = {'split_seeds': args.split_seeds, 'per_split': {}}

    for si, seed in enumerate(args.split_seeds):
        idx = grouped_split(d['group'], seed=seed, stratify=d['y_game'])
        folds = assert_folds_ok(d, idx, f'split{seed}')
        print('\n=== split seed %d  (test %d examples, %.1f%% cheat-side)'
              % (seed, folds['test']['n'], 100 * folds['test']['pos_frac']),
              flush=True)
        frames = {st: fit_stack(d, st, idx, args.epochs, args.seeds)
                  for st in STACKS}
        bands = band_order(frames[BASELINE]['band'])
        blocks = {}

        blocks['all'] = q1q3_block(frames, bands, None, args.reps, 'all moves')
        show(blocks['all'])

        if si == 0:      # the filters are run once, on the primary split
            m = frames[BASELINE]['ply'] >= args.drop_plies
            blocks['no_opening'] = q1q3_block(
                frames, bands, m, args.reps, f'ply >= {args.drop_plies}')
            show(blocks['no_opening'])

            if clocks:
                m = clock_mask(frames[BASELINE], clocks, args.min_clock)
                dropped = int((~m).sum())
                blocks['no_timepressure'] = q1q3_block(
                    frames, bands, m, args.reps,
                    'clock >= %.0fs (dropped %d)' % (args.min_clock, dropped))
                show(blocks['no_timepressure'])

            for name, edges in ALT_BANDS.items():
                alt = rebin(frames[BASELINE]['elo'], edges)
                for st in frames:
                    frames[st]['band'] = alt
                ab = band_order(alt)
                blocks['bands_' + name] = q1q3_block(
                    frames, ab, None, args.reps, 'bands=' + name)
                show(blocks['bands_' + name])
            for st in frames:      # restore the primary banding
                frames[st]['band'] = rebin(
                    frames[st]['elo'],
                    [(1000, 1300), (1300, 1600), (1600, 1900),
                     (1900, 2200), (2200, 2600)])

        res['per_split'][str(seed)] = {'folds': folds, 'blocks': blocks}

    print('\n### split-seed stability (all moves)\n')
    print('  %-10s' % 'stack' + ''.join('%22s' % ('seed ' + str(s))
                                        for s in args.split_seeds))
    for st in STACKS:
        row = '  %-10s' % st
        for s in args.split_seeds:
            b = res['per_split'][str(s)]['blocks']['all']['auc'].get(st)
            row += '%22s' % (('%.4f [%.3f,%.3f]'
                              % (b['point'], b['ci_lo'], b['ci_hi']))
                             if b else 'n/a')
        print(row)
    print()
    print('  crossover slope (clean vs sf) by split seed:')
    for s in args.split_seeds:
        b = res['per_split'][str(s)]['blocks']['all']['crossover'].get('clean')
        print('    seed %-6d %s' % (s, C.fmt(b)))

    with open(args.out if os.path.isabs(args.out)
              else os.path.join(here, args.out), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print('\n  wrote %s' % args.out)


if __name__ == '__main__':
    main()
