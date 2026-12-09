#!/usr/bin/env python3
"""
split_banned.py — separate games involving later-banned accounts.

Two problems solved at once.

CONTAMINATION. 11.7% of the real games in the corpus involve a player Lichess
has since closed for a terms-of-service breach — 30.3% in the 2300-2500 band.
Those games currently sit in the CLEAN class, so an unknown fraction of the
negatives are really positives, and worst exactly in the band the study is
about. Left alone they cap the achievable false-positive rate and make the
headline claim unfalsifiable.

VALIDATION. The same games are the only contact this study has with ground
truth. A detector trained purely on synthetic injection should rank real
sanctioned accounts above matched controls; that is a far stronger result than
any synthetic-only number.

So the split serves both: the flagged games leave the training corpus and
become a held-out validation set.

Caveats that must travel with this set:
  * `tosViolation` covers every ToS breach, not only engine use.
  * It is per ACCOUNT, not per game or per move. A banned player's games are not
    all cheated and we cannot know which moves were assisted.
  * Bans postdate the games by years, so this is weak, delayed, game-level
    evidence — usable for ranking and for a case study, never as a per-move
    label or a training target.

Usage
-----
  python split_banned.py --banned ../study_data/banned_players.json \
                         --data-dir ../study_data
"""

import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--banned', default='../study_data/banned_players.json')
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--out-prefix', default='validation_banned')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    rel = lambda p: p if os.path.isabs(p) else os.path.join(here, p)
    dd = rel(args.data_dir)

    banned = set(json.load(open(rel(args.banned), encoding='utf-8'))['flagged'])
    print(f'  {len(banned)} flagged accounts')

    # meta files carry the usernames; label files carry the game records
    kept, moved = [], []
    for meta_path in sorted(glob.glob(os.path.join(dd, 'real_*_meta.jsonl'))):
        band = os.path.basename(meta_path).replace('_meta.jsonl', '')
        lbl_path = os.path.join(dd, f'{band}_inj_labels.jsonl')
        if not os.path.isfile(lbl_path):
            print(f'  skip {band}: no injected labels yet')
            continue

        # meta is indexed by fetch order, labels by injection order; both derive
        # from the same PGN read sequentially, so align on Site URL
        site_players = {}
        for line in open(meta_path, encoding='utf-8'):
            r = json.loads(line)
            site_players[r.get('site', '')] = (
                (r.get('white') or '').lower(), (r.get('black') or '').lower())

        rows = [json.loads(l) for l in open(lbl_path, encoding='utf-8')]
        clean_rows, flag_rows = [], []
        for r in rows:
            w, b = site_players.get(r.get('site', ''), ('', ''))
            hit = [c for c, u in (('white', w), ('black', b)) if u in banned]
            if hit:
                r = dict(r)
                r['banned_side'] = hit
                r['banned_users'] = [u for u in (w, b) if u in banned]
                flag_rows.append(r)
            else:
                clean_rows.append(r)

        # rewrite the shard without the flagged games
        with open(lbl_path, 'w', encoding='utf-8') as f:
            for r in clean_rows:
                f.write(json.dumps(r) + '\n')

        # A split shard is DELIBERATELY below the target count. Without this
        # marker the build reads "short" as "incomplete" and tops it back up —
        # which is exactly what happened once, re-adding the banned games and
        # leaving 161 duplicated or mispaired rows behind.
        with open(lbl_path.replace('_labels.jsonl', '.final'), 'w',
                  encoding='utf-8') as f:
            f.write(f'{len(clean_rows)} games; {len(flag_rows)} removed as '
                    f'later-banned accounts. Do not top up.\n')
        kept.append((band, len(clean_rows)))
        moved.extend(flag_rows)
        print(f'  {band:20s} kept {len(clean_rows):4d}  moved {len(flag_rows):4d}')

    out = os.path.join(dd, f'{args.out_prefix}_labels.jsonl')

    # Re-running this script finds nothing left to move, and writing that empty
    # result would destroy a good validation set. overnight.sh called it a
    # second time and did exactly that, wiping 119 games. Never shrink an
    # existing set to nothing.
    #
    # Note the validation set is now built independently by build_validation.py,
    # straight from the source PGNs, which is both safer and more correct: the
    # games it produces carry no injected cheat moves, whereas 52 of the 119
    # moved here had been synthetically injected as well — incoherent for games
    # meant to serve as REAL-suspicion evidence.
    existing = 0
    if os.path.isfile(out):
        with open(out, encoding='utf-8', errors='replace') as f:
            existing = sum(1 for _ in f)
    if not moved and existing:
        print(f'  nothing left to move; keeping existing {existing}-game set')
    else:
        with open(out, 'w', encoding='utf-8') as f:
            for r in moved:
                f.write(json.dumps(r) + '\n')

    n_cheat = sum(1 for r in moved if r.get('phase') == 'cheat')
    print()
    print(f'  validation set: {len(moved)} games -> {out}')
    print(f'    of which synthetically injected: {n_cheat} '
          f'(exclude these; the point of the set is REAL suspicion)')
    print(f'    usable real-suspicion games: {len(moved) - n_cheat}')
    print(f'  training corpus now: {sum(n for _, n in kept)} real games')


if __name__ == '__main__':
    main()
