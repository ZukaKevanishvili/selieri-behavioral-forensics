#!/usr/bin/env python3
"""
check_banned.py — find players in the corpus whose accounts Lichess later closed.

Lichess sets `tosViolation: true` on accounts closed for a terms-of-service
breach, and engine assistance is the most common cause. The games in the corpus
are from 2017, so any account banned since then carries the flag today. That
gives a *weak, real* cheat label: no synthetic injection, actual humans who were
actually sanctioned.

Two important caveats for the paper:
  * tosViolation covers every ToS breach, not only engine use — boosting,
    ratings manipulation, abuse. So it is a noisy positive.
  * The flag is per ACCOUNT, not per game or per move. A banned player's games
    are not all cheated, and we cannot know which moves were assisted. This is
    game-level weak supervision at best, and is unusable as a per-move label.

So this is a validation set, not a training set: a detector trained on the
synthetic corpus should score these players higher than matched controls. That
is a much stronger claim than any synthetic-only result.

Usage
-----
  python check_banned.py --meta ../study_data/real_*_meta.jsonl \
                         --out ../study_data/banned_players.json
"""

import argparse
import glob
import json
import os
import sys
import time

import requests

BULK = 'https://lichess.org/api/users'   # POST, up to 300 ids, comma separated


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--meta', nargs='+', required=True,
                    help='meta jsonl files from fetch_lichess.py (globs ok)')
    ap.add_argument('--out', default='../study_data/banned_players.json')
    ap.add_argument('--batch', type=int, default=300)
    ap.add_argument('--sleep', type=float, default=1.5,
                    help='pause between requests; Lichess rate-limits politely')
    args = ap.parse_args()

    paths = []
    for pat in args.meta:
        paths.extend(glob.glob(pat))
    if not paths:
        sys.exit('no meta files matched')

    players, by_band = {}, {}
    for p in paths:
        band = os.path.basename(p).replace('_meta.jsonl', '')
        with open(p, encoding='utf-8') as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                for col in ('white', 'black'):
                    u = (r.get(col) or '').strip()
                    if u and u != '?':
                        players.setdefault(u.lower(), set()).add(band)
                        by_band.setdefault(band, set()).add(u.lower())

    ids = sorted(players)
    print(f'  {len(ids)} distinct players across {len(paths)} bands')

    flagged, checked = {}, 0
    for i in range(0, len(ids), args.batch):
        chunk = ids[i:i + args.batch]
        try:
            resp = requests.post(BULK, data=','.join(chunk), timeout=60)
            if resp.status_code == 429:
                print('    rate limited, backing off 60s')
                time.sleep(60)
                resp = requests.post(BULK, data=','.join(chunk), timeout=60)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f'    batch {i//args.batch}: FAILED {type(e).__name__}: {e}')
            continue
        checked += len(chunk)
        for u in data:
            uid = (u.get('id') or '').lower()
            if u.get('tosViolation'):
                flagged[uid] = {
                    'bands': sorted(players.get(uid, [])),
                    'disabled': bool(u.get('disabled')),
                }
        print(f'    checked {checked}/{len(ids)}  flagged so far {len(flagged)}')
        time.sleep(args.sleep)

    out = {
        'checked': checked,
        'n_players': len(ids),
        'n_flagged': len(flagged),
        'rate': (len(flagged) / checked) if checked else 0.0,
        'flagged': flagged,
    }
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)

    print()
    print(f'  flagged (tosViolation): {len(flagged)}/{checked} = '
          f'{out["rate"]:.2%}')
    per_band = {}
    for uid, info in flagged.items():
        for b in info['bands']:
            per_band[b] = per_band.get(b, 0) + 1
    for b in sorted(per_band):
        tot = len(by_band.get(b, []))
        print(f'    {b:20s} {per_band[b]:4d} flagged of {tot:4d} players '
              f'({per_band[b]/max(tot,1):.2%})')
    print(f'\n  written: {args.out}')


if __name__ == '__main__':
    main()
