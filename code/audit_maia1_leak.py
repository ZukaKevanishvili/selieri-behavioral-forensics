#!/usr/bin/env python3
"""
audit_maia1_leak.py — enumerate exactly which Maia-1 columns carry the
"Maia-1 did not list this move" signal, and how strongly, per corpus arm.

The audit trail has to be explicit, so this does not assume the affected set is
"the columns that go non-finite". When lc0 omits a move from VerboseMoveStats
the whole Maia-1 block degenerates at once, and only some of that shows up as
NaN:

  non-finite   maia_move_rating, maia_argmax_level, maia_entropy,
               maia_rating_gap            (tot == 0)
               maia_monotonicity, maia_slope_norm  (flat policy, separate cause)
  exactly 0.0  maia_max_prob, maia_prob_slope, every maia<lv>_prob
  fixed value  every maia<lv>_rank (falls to the out-of-list rank),
               every maia<lv>_top1 (0)

So a column can be free of NaN and still be a perfect shortcut. What matters is
whether a column takes a distinctive value at a rate that differs by class:
that is the quantity a classifier can exploit.

Reports, per column and per arm, the rate of the degenerate value on injected
plies vs clean plies, and the ratio between them.
"""

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selieri_data import MAIA1_LEVELS, source_of  # noqa: E402

DERIVED = ['maia_move_rating', 'maia_argmax_level', 'maia_max_prob',
           'maia_entropy', 'maia_prob_slope', 'maia_monotonicity',
           'maia_slope_norm', 'maia_rating_gap']
PER_LEVEL = [f'maia{lv}_{s}' for lv in MAIA1_LEVELS
             for s in ('rank', 'prob', 'top1')]
ALL_MAIA1 = PER_LEVEL + DERIVED

# The arms where the leak is structural: Maia-1 both generated the "human"
# moves and is being asked to judge them.
SYNTHETIC_ARMS = ('synthetic', 'synthetic_matched', 'hybrid')


def degenerate(col, v):
    """Is this the value the column takes when Maia-1 omitted the move?"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return True                      # None / non-numeric
    if not math.isfinite(f):
        return True
    if col.endswith('_prob') or col in ('maia_max_prob', 'maia_prob_slope'):
        return f == 0.0
    if col.endswith('_top1'):
        return f == 0.0
    if col.endswith('_rank'):
        # unlisted moves fall to len(order)+1; lc0 lists ~top 20, so any rank
        # beyond that is the out-of-list bucket rather than a real ranking
        return f >= 21
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--suffix', default='_v2')
    ap.add_argument('--min-ratio', type=float, default=2.0,
                    help='flag a column as leaking above this injected/clean ratio')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    # (arm, col) -> [inj_n, inj_deg, cln_n, cln_deg]
    acc = defaultdict(lambda: [0, 0, 0, 0])
    tail = f'{args.suffix}_features.jsonl'

    for path in sorted(glob.glob(os.path.join(dd, f'*{tail}'))):
        shard = os.path.basename(path)[:-len(tail)]
        arm = source_of(shard)
        for line in open(path, encoding='utf-8'):
            r = json.loads(line)
            n = r.get('moves_count') or 0
            wl = r.get('white_labels') or [0] * n
            bl = r.get('black_labels') or [0] * n
            for c in ALL_MAIA1:
                v = r.get(c) or []
                if len(v) != n:
                    continue
                a = acc[(arm, c)]
                for i in range(n):
                    d = degenerate(c, v[i])
                    if wl[i] or bl[i]:
                        a[0] += 1
                        a[1] += d
                    else:
                        a[2] += 1
                        a[3] += d

    arms = sorted({k[0] for k in acc})
    synth = [a for a in arms if a in SYNTHETIC_ARMS]

    print('  Degenerate-value rate (Maia-1 omitted the move), injected vs clean')
    print()
    header = '  %-22s' % 'column'
    for a in arms:
        header += '%22s' % a
    print(header)
    print('  ' + '-' * (len(header) - 2))

    leaking = []
    for c in ALL_MAIA1:
        row = '  %-22s' % c
        worst = 0.0
        for a in arms:
            i_n, i_d, c_n, c_d = acc[(a, c)]
            if not (i_n or c_n):
                row += '%22s' % '-'
                continue
            ir = 100 * i_d / max(i_n, 1)
            cr = 100 * c_d / max(c_n, 1)
            ratio = (ir / cr) if cr else (float('inf') if ir else 0.0)
            if a in SYNTHETIC_ARMS:
                worst = max(worst, ratio if math.isfinite(ratio)
                            else (999.0 if ir else 0.0))
            txt = '%5.2f/%5.2f=%sx' % (
                ir, cr, ('inf' if math.isinf(ratio) else '%.1f' % ratio))
            row += '%22s' % txt
        print(row)
        if worst >= args.min_ratio:
            leaking.append((c, worst))

    print()
    print('  Columns whose degenerate value is >=%.1fx more common on injected'
          % args.min_ratio)
    print('  plies in at least one synthetic arm (%s):'
          % ', '.join(synth))
    for c, w in sorted(leaking, key=lambda t: -t[1]):
        print('    %-24s worst ratio %s'
              % (c, 'inf' if w >= 999 else '%.1fx' % w))
    print()
    print('  %d of %d Maia-1 columns implicated.' % (len(leaking), len(ALL_MAIA1)))
    print()
    print('  Full Maia-1 block (dropped wholesale from synthetic / matched /')
    print('  hybrid analyses — both for this leak and for generator/evaluator')
    print('  circularity, since Maia-1 also generated those "humans"):')
    for i in range(0, len(ALL_MAIA1), 3):
        print('    ' + '  '.join('%-24s' % c for c in ALL_MAIA1[i:i + 3]))


if __name__ == '__main__':
    main()
