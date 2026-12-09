#!/usr/bin/env python3
"""
check_v2_schema.py — verify a v2 feature file before trusting 10 hours of it.

Checks each expected column actually exists, is a per-ply array of the right
length, and carries real variation. The last check is the point: a misnamed
column is not a crash, it is a column of zeros that a classifier will happily
consume as signal, and the naming mismatch that produced
`maia3__move_rating` against a registered `maia3_move_rating` would have
looked exactly like that.

  python check_v2_schema.py --file ../study_data/smoke/v2_smoke.jsonl
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selieri_data import FEATURE_GROUPS, MAIA3_PROBES  # noqa: E402


def finite(v):
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--file', required=True)
    ap.add_argument('--group', default='all', choices=sorted(FEATURE_GROUPS))
    ap.add_argument('--expect-schema', default='v2-sf-maia1-maia2-maia3')
    args = ap.parse_args()

    cols = FEATURE_GROUPS[args.group]
    rows = [json.loads(l) for l in open(args.file, encoding='utf-8')]
    if not rows:
        raise SystemExit(f'{args.file} is empty')
    print(f'  {len(rows)} rows, checking {len(cols)} "{args.group}" columns')

    problems = []
    stats = {c: {'n': 0, 'nonzero': 0, 'finite': 0, 'lo': None, 'hi': None}
             for c in cols}

    for r in rows:
        n = r.get('moves_count') or 0
        if r.get('schema') != args.expect_schema:
            problems.append(f'g{r.get("game_id")}: schema '
                            f'{r.get("schema")!r} != {args.expect_schema!r}')
        for c in cols:
            if c not in r:
                problems.append(f'g{r.get("game_id")}: MISSING column {c}')
                continue
            v = r[c]
            if not isinstance(v, list):
                problems.append(f'g{r.get("game_id")}: {c} is {type(v).__name__}, '
                                f'expected list')
                continue
            if len(v) != n:
                problems.append(f'g{r.get("game_id")}: {c} has {len(v)} values '
                                f'for {n} plies')
                continue
            st = stats[c]
            for x in v:
                st['n'] += 1
                if finite(x):
                    st['finite'] += 1
                    f = float(x)
                    if f != 0.0:
                        st['nonzero'] += 1
                    st['lo'] = f if st['lo'] is None else min(st['lo'], f)
                    st['hi'] = f if st['hi'] is None else max(st['hi'], f)

    dead = [c for c in cols if stats[c]['n'] and stats[c]['nonzero'] == 0]
    constant = [c for c in cols
                if stats[c]['n'] and stats[c]['lo'] is not None
                and stats[c]['lo'] == stats[c]['hi'] and c not in dead]
    unfinite = [c for c in cols
                if stats[c]['n'] and stats[c]['finite'] < stats[c]['n']]

    print()
    print('  --- Maia-3 channel (the new one) ---')
    m3 = [f'maia3_{lv}_prob' for lv in MAIA3_PROBES] + \
         ['maia3_move_rating', 'maia3_prob_slope', 'maia3_monotonicity',
          'maia3_entropy', 'maia3_max_prob', 'maia3_slope_norm']
    for c in m3:
        st = stats.get(c)
        if st is None or not st['n']:
            print(f'  {c:24s} ABSENT')
            continue
        print(f'  {c:24s} n={st["n"]:4d} nonzero={st["nonzero"]:4d} '
              f'range [{st["lo"]:.4f}, {st["hi"]:.4f}]')

    print()
    if problems:
        print(f'  {len(problems)} STRUCTURAL PROBLEM(S):')
        for p in problems[:20]:
            print(f'    {p}')
        if len(problems) > 20:
            print(f'    ... and {len(problems) - 20} more')
    else:
        print('  structure OK: every column present, list-typed, ply-aligned')

    if dead:
        print(f'  {len(dead)} ALL-ZERO column(s) — likely a naming mismatch: '
              f'{dead[:8]}')
    if unfinite:
        # Expected, and confined to the Maia-1 derived columns. lc0 reports
        # VerboseMoveStats only for the moves it lists, so a move outside that
        # list gets probability 0 at every ladder level and the weighted mean
        # over the ladder is undefined — measured at 2.2% of plies in v1 and
        # 2.6% here, i.e. unchanged. Maia-2 and Maia-3 emit a full softmax over
        # legal moves and never produce one. A warning, not a failure.
        print(f'  {len(unfinite)} column(s) with non-finite values '
              f'(expected for maia1 derived cols): {unfinite[:8]}')
        unexpected = [c for c in unfinite if not c.startswith('maia_')]
        if unexpected:
            print(f'  UNEXPECTED non-finite outside the Maia-1 block: '
                  f'{unexpected[:8]}')
    if constant:
        print(f'  {len(constant)} constant column(s) (may be legitimate): '
              f'{constant[:8]}')

    bad = bool(problems or dead
               or [c for c in unfinite if not c.startswith('maia_')])
    print()
    print('  VERDICT:', 'FAIL' if bad else 'PASS')
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
