#!/usr/bin/env python3
"""
sanctioned_audit.py — audit the weak-label external validation set.

This set is the study's only contact with real-world cheating. It is NOT ground
truth: the label is "this account was later closed by Lichess for computer
assistance", which says nothing about which moves were assisted, or even that
every game in the set involved assistance. It is a weak, account-level label
and every claim built on it must be stated that way.

Because it is the only external check, it is also where a leak would be most
damaging and least visible. This audits what is actually in it:

  * unique sanctioned accounts and games per account
  * the same-game control design (the opponent of each flagged account)
  * rating, date and time-control distributions
  * repeated opponents, which would break the independence of the controls
  * overlap with the training corpus, by account and by game
  * duplicate games and duplicate positions
  * the clustering unit the analysis must use
"""

import argparse
import collections
import hashlib
import json
import os
import sys

import chess.pgn


def load_meta(pgn_path):
    """site -> (white, black, date, time control, ratings, opening ply hash)."""
    meta = {}
    with open(pgn_path, encoding='utf-8') as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            h = g.headers
            moves = [m.uci() for m in g.mainline_moves()]
            meta[h.get('Site', '')] = {
                'white': (h.get('White') or '').lower(),
                'black': (h.get('Black') or '').lower(),
                'date': h.get('UTCDate') or h.get('Date') or '',
                'tc': h.get('TimeControl') or '',
                'welo': h.get('WhiteElo') or '',
                'belo': h.get('BlackElo') or '',
                'n_plies': len(moves),
                'movehash': hashlib.sha1(
                    ' '.join(moves).encode()).hexdigest()[:16],
                'open12': ' '.join(moves[:12]),
            }
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--out', default='../study_data/FINAL_sanctioned_audit.json')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    lbl = [json.loads(l) for l in
           open(os.path.join(dd, 'validation_banned_labels.jsonl'),
                encoding='utf-8')]
    meta = load_meta(os.path.join(dd, 'validation_banned_games.pgn'))
    R = {'n_label_rows': len(lbl), 'n_pgn_games': len(meta)}
    print('  %d label rows, %d PGN games' % (len(lbl), len(meta)))

    # ---- which side is the sanctioned account, and who is the control
    flagged, controls, per_account = [], [], collections.Counter()
    rows = []
    for r in lbl:
        site = r.get('site', '')
        m = meta.get(site)
        if not m:
            continue
        tw = int(r.get('game_target_white', 0))
        tb = int(r.get('game_target_black', 0))
        for side, tgt, user, elo in (('W', tw, m['white'], m['welo']),
                                     ('B', tb, m['black'], m['belo'])):
            rows.append({'site': site, 'side': side, 'target': tgt,
                         'user': user, 'elo': elo, 'date': m['date'],
                         'tc': m['tc'], 'n_plies': m['n_plies'],
                         'movehash': m['movehash'], 'open12': m['open12']})
            if tgt:
                flagged.append(user)
                per_account[user] += 1
            else:
                controls.append(user)

    R['n_examples'] = len(rows)
    R['n_positive'] = sum(r['target'] for r in rows)
    R['n_negative'] = len(rows) - R['n_positive']
    R['n_unique_sanctioned_accounts'] = len(set(flagged))
    R['n_unique_control_accounts'] = len(set(controls))
    print('  %d (game, side) examples: %d sanctioned, %d control'
          % (R['n_examples'], R['n_positive'], R['n_negative']))
    print('  %d unique sanctioned accounts, %d unique control accounts'
          % (R['n_unique_sanctioned_accounts'],
             R['n_unique_control_accounts']))

    gpa = collections.Counter(per_account.values())
    R['games_per_sanctioned_account'] = dict(sorted(gpa.items()))
    print('  games per sanctioned account: '
          + ', '.join('%d acct with %d' % (v, k) for k, v in sorted(gpa.items())))
    R['max_games_one_account'] = max(per_account.values()) if per_account else 0

    # ---- same-game control integrity
    both = collections.Counter()
    for r in rows:
        both[r['site']] += r['target']
    R['games_with_one_flagged_side'] = sum(1 for v in both.values() if v == 1)
    R['games_with_two_flagged_sides'] = sum(1 for v in both.values() if v == 2)
    R['games_with_no_flagged_side'] = sum(1 for v in both.values() if v == 0)
    print('  same-game design: %d games with exactly one flagged side, '
          '%d with two, %d with none'
          % (R['games_with_one_flagged_side'],
             R['games_with_two_flagged_sides'],
             R['games_with_no_flagged_side']))

    # ---- repeated opponents would break control independence
    ctrl_rep = collections.Counter(controls)
    R['controls_appearing_more_than_once'] = sum(1 for v in ctrl_rep.values()
                                                 if v > 1)
    R['max_control_repeats'] = max(ctrl_rep.values()) if ctrl_rep else 0
    print('  control accounts appearing more than once: %d (max %d)'
          % (R['controls_appearing_more_than_once'],
             R['max_control_repeats']))

    # ---- distributions
    elos = [int(r['elo']) for r in rows if str(r['elo']).isdigit()]
    if elos:
        import numpy as np
        q = np.percentile(elos, [5, 25, 50, 75, 95])
        R['elo_percentiles'] = {k: float(v) for k, v in
                                zip(['p5', 'p25', 'p50', 'p75', 'p95'], q)}
        R['elo_min'], R['elo_max'] = int(min(elos)), int(max(elos))
        print('  rating: min %d, median %.0f, max %d'
              % (min(elos), q[2], max(elos)))
        pos_e = [int(r['elo']) for r in rows
                 if r['target'] and str(r['elo']).isdigit()]
        neg_e = [int(r['elo']) for r in rows
                 if not r['target'] and str(r['elo']).isdigit()]
        R['elo_mean_sanctioned'] = float(np.mean(pos_e)) if pos_e else None
        R['elo_mean_control'] = float(np.mean(neg_e)) if neg_e else None
        print('    mean rating: sanctioned %.0f vs control %.0f'
              % (R['elo_mean_sanctioned'], R['elo_mean_control']))

    R['time_controls'] = dict(collections.Counter(r['tc'] for r in rows)
                              .most_common(8))
    R['dates'] = dict(collections.Counter(r['date'][:7] for r in rows
                                          if r['date']).most_common(12))
    print('  time controls: %s' % R['time_controls'])
    print('  months: %s' % R['dates'])

    # ---- duplicates
    mh = collections.Counter(r['movehash'] for r in rows)
    R['duplicate_games'] = sum(1 for v in mh.values() if v > 2)
    op = collections.Counter(r['open12'] for r in rows)
    R['most_common_12ply_opening_count'] = op.most_common(1)[0][1] if op else 0
    R['unique_12ply_openings'] = len(op)
    print('  duplicate move-sequences beyond the two sides: %d'
          % R['duplicate_games'])
    print('  unique 12-ply openings: %d (most common appears %d times)'
          % (R['unique_12ply_openings'], R['most_common_12ply_opening_count']))

    # ---- overlap with the TRAINING corpus, the leak that would matter most
    # The reference set must be what ACTUALLY TRAINS, which is the injected
    # label files. real_*_meta.jsonl lists every game originally fetched,
    # including the ones split_banned.py later moved into this validation set,
    # so comparing against meta reports a 100% overlap that is an artefact of
    # the wrong reference set rather than a leak.
    train_sites = set()
    for name in os.listdir(dd):
        if name.startswith('real_') and name.endswith('_inj_labels.jsonl'):
            for line in open(os.path.join(dd, name), encoding='utf-8'):
                try:
                    train_sites.add(json.loads(line).get('site', ''))
                except Exception:
                    pass
    site_users = {}
    for name in os.listdir(dd):
        if name.startswith('real_') and name.endswith('_meta.jsonl'):
            for line in open(os.path.join(dd, name), encoding='utf-8'):
                try:
                    m = json.loads(line)
                except Exception:
                    continue
                site_users[m.get('site', '')] = (
                    (m.get('white') or '').lower(),
                    (m.get('black') or '').lower())
    train_users = set()
    for st in train_sites:
        for u in site_users.get(st, ()):
            if u:
                train_users.add(u)
    val_users = set(flagged) | set(controls)
    val_sites = {r['site'] for r in rows}
    R['train_accounts'] = len(train_users)
    R['account_overlap_with_training'] = sorted(val_users & train_users)[:20]
    R['n_account_overlap'] = len(val_users & train_users)
    R['n_game_overlap'] = len(val_sites & train_sites)
    print('  OVERLAP with training corpus: %d accounts, %d games'
          % (R['n_account_overlap'], R['n_game_overlap']))
    if R['n_account_overlap']:
        print('    overlapping accounts: %s'
              % R['account_overlap_with_training'][:10])

    R['clustering_unit'] = ('account — an account contributes up to %d games '
                            'and both classes share games, so intervals must '
                            'resample accounts, not games or moves'
                            % R['max_games_one_account'])
    R['label_strength'] = ('WEAK, account-level: "later closed for computer '
                           'assistance". Not per-move ground truth and not '
                           'proof that any specific game was assisted.')

    with open(args.out if os.path.isabs(args.out)
              else os.path.join(here, args.out), 'w', encoding='utf-8') as f:
        json.dump(R, f, indent=2, default=str)
    print('\n  wrote %s' % args.out)


if __name__ == '__main__':
    main()
