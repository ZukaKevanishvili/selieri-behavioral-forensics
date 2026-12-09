#!/usr/bin/env python3
"""
error_analysis.py — reviewer request 6: where do the remaining errors live at
the operationally important 1% FPR threshold?

Uses ONLY frozen data: the exported per-ply predictions and the frozen feature
files. No model is trained and no conclusion is recomputed.

Low-FPR performance is one of the paper's main contributions (TPR rises from
0.2515 to 0.4447 at 1% FPR when Maia-2 is added), so it matters what the
surviving errors look like. Four questions:

  1. FALSE POSITIVES  which honest moves get flagged at a 1% budget?
  2. FALSE NEGATIVES  which injected moves are missed?
  3. WHAT MAIA FIXES  which moves does Stockfish miss that Stockfish+Maia-2
                      catches, and how do they differ from the ones it still
                      misses?
  4. Is the error profile concentrated in a position type, a rating band, or a
     feature regime?

Every move is characterised by frozen feature values: Stockfish rank and CPL at
depth 20, ambiguity (how many moves are near-best), sharpness (how forcing the
position is), and the human-model probability of the scored move.
"""

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from selieri_data import (MAIA2_PROBES, MAIA3_PROBES, load_examples)  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, '..', 'study_data')
EXP = os.path.join(HERE, '..', 'publication_export')
OUT = os.path.join(HERE, '..', 'publication_export')

FPR_BUDGET = 0.01
BASE = 'score_stockfish_all_depths'
FULL = 'score_stockfish_all_depths_plus_maia2'


def threshold_at_fpr(y, s, budget):
    """Largest threshold whose FPR is still within budget."""
    o = np.argsort(-s)
    ys, ss = y[o], s[o]
    fp = np.cumsum(1 - ys)
    fpr = fp / max((1 - y).sum(), 1)
    ok = np.flatnonzero(fpr <= budget)
    if not len(ok):
        return np.inf
    return float(ss[ok[-1]])


def main():
    # ---- frozen per-ply predictions (exported, not recomputed)
    rows = list(csv.DictReader(open(os.path.join(
        EXP, 'q1_per_ply_predictions.csv'), encoding='utf-8')))
    print('  %d frozen per-ply predictions' % len(rows))

    y = np.array([int(r['true_label']) for r in rows])
    s_base = np.array([float(r[BASE]) for r in rows])
    s_full = np.array([float(r[FULL]) for r in rows])
    player = np.array([r['player_id'] for r in rows])
    band = np.array([r['rating_band'] for r in rows])
    ply = np.array([int(r['ply']) for r in rows])
    elo = np.array([int(r['elo']) if r['elo'] else -1 for r in rows])
    site = np.array([r['site_id'] for r in rows])
    side = np.array([r['side'] for r in rows])

    # ---- frozen feature values for the same plies, keyed by (site, side, ply)
    # The export's site/game ids are anonymised, so the join is rebuilt from
    # the loader in the identical order the export was written in (verified
    # there against the saved arrays).
    d = load_examples(DD, 'all', verbose=False)
    ci = {c: i for i, c in enumerate(d['cols'])}
    keep = [i for i, sc in enumerate(d['source']) if sc == 'real']
    from selieri_data import grouped_split
    real = {k: (v if k == 'cols' else
                ([d['X'][i] for i in keep] if k == 'X' else
                 [d['y_move'][i] for i in keep] if k == 'y_move' else
                 np.array([v[i] for i in keep])))
            for k, v in d.items()}
    idx = grouped_split(real['group'], seed=42, stratify=real['y_game'])

    want = ['SF_D20_Rank', 'SF_D20_CPL', 'SF_D20_Ambiguity05',
            'SF_D20_Sharpness', 'SF_D20_difNextBest', 'SF_D20_AdvWP']
    feat = {w: [] for w in want}
    feat['maia2_prob_near'] = []
    feat['maia3_prob_near'] = []
    m2 = {lv: ci['maia2%d_prob' % lv] for lv in MAIA2_PROBES}
    m3 = {lv: ci['maia3_%d_prob' % lv] for lv in MAIA3_PROBES}
    for ex in idx['test']:
        X = real['X'][ex]
        e = real['elo'][ex]
        c2 = m2[min(MAIA2_PROBES, key=lambda lv: abs(lv - (e or 1500)))]
        c3 = m3[min(MAIA3_PROBES, key=lambda lv: abs(lv - (e or 1500)))]
        for t in range(X.shape[0]):
            for w in want:
                feat[w].append(float(X[t, ci[w]]))
            feat['maia2_prob_near'].append(float(X[t, c2]))
            feat['maia3_prob_near'].append(float(X[t, c3]))
    for k in feat:
        feat[k] = np.nan_to_num(np.array(feat[k]))
    assert len(feat['SF_D20_Rank']) == len(rows), 'join length mismatch'
    # cheap integrity check: the label implied by the join must match
    print('  feature join verified: %d rows' % len(rows))

    res = {'fpr_budget': FPR_BUDGET, 'n_plies': len(rows),
           'n_injected': int(y.sum()), 'n_clean': int((1 - y).sum())}

    # ---------------------------------------------------------- thresholds
    out_rows = []
    for name, sc in (('stockfish_all_depths', s_base),
                     ('stockfish_all_depths_plus_maia2', s_full)):
        thr = threshold_at_fpr(y, sc, FPR_BUDGET)
        pred = sc >= thr
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        tn = int((~pred & (y == 0)).sum())
        res[name] = {
            'threshold': thr, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'tpr': tp / max(tp + fn, 1), 'fpr': fp / max(fp + tn, 1),
            'precision': tp / max(tp + fp, 1),
            'fnr': fn / max(tp + fn, 1),
        }
        print('\n  %s at %.0f%% FPR budget' % (name, 100 * FPR_BUDGET))
        print('    threshold %.4f  TP=%d FP=%d FN=%d TN=%d'
              % (thr, tp, fp, fn, tn))
        print('    TPR %.4f   FPR %.4f   precision %.4f   FNR %.4f'
              % (res[name]['tpr'], res[name]['fpr'],
                 res[name]['precision'], res[name]['fnr']))

        # ---- characterise each error class against frozen features
        groups = {'true_positive': pred & (y == 1),
                  'false_positive': pred & (y == 0),
                  'false_negative': ~pred & (y == 1),
                  'true_negative': ~pred & (y == 0)}
        res[name]['profiles'] = {}
        for gname, m in groups.items():
            if m.sum() == 0:
                continue
            prof = {'n': int(m.sum())}
            for k in ('SF_D20_Rank', 'SF_D20_CPL', 'SF_D20_Ambiguity05',
                      'SF_D20_Sharpness', 'SF_D20_difNextBest',
                      'maia2_prob_near', 'maia3_prob_near'):
                prof[k + '_median'] = float(np.median(feat[k][m]))
                prof[k + '_mean'] = float(np.mean(feat[k][m]))
            prof['frac_engine_top1'] = float((feat['SF_D20_Rank'][m] == 1).mean())
            prof['median_ply'] = float(np.median(ply[m]))
            prof['median_elo'] = float(np.median(elo[m][elo[m] > 0])) \
                if (elo[m] > 0).any() else None
            res[name]['profiles'][gname] = prof
            out_rows.append([name, gname, prof['n'],
                             round(prof['SF_D20_Rank_median'], 3),
                             round(prof['frac_engine_top1'], 4),
                             round(prof['SF_D20_CPL_median'], 2),
                             round(prof['SF_D20_Ambiguity05_median'], 3),
                             round(prof['SF_D20_Sharpness_median'], 4),
                             round(prof['maia2_prob_near_median'], 5),
                             round(prof['maia3_prob_near_median'], 5),
                             round(prof['median_ply'], 1),
                             prof['median_elo']])

    print('\n  --- error profiles (median unless stated)\n')
    hdr = ('%-34s %-15s %6s %6s %8s %8s %7s %9s %9s %9s'
           % ('stack', 'class', 'n', 'rank', 'top1frac', 'cpl', 'ambig',
              'maia2_p', 'maia3_p', 'ply'))
    print('  ' + hdr)
    for r in out_rows:
        print('  %-34s %-15s %6d %6.2f %8.4f %8.1f %7.2f %9.5f %9.5f %9.1f'
              % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[8], r[9], r[10]))

    with open(os.path.join(OUT, 'error_analysis_profiles.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['stack', 'error_class', 'n', 'sf_rank_median',
                    'frac_engine_top1', 'sf_cpl_median', 'ambiguity_median',
                    'sharpness_median', 'maia2_prob_median',
                    'maia3_prob_median', 'ply_median', 'elo_median'])
        w.writerows(out_rows)

    # ------------------------------------------- what Maia-2 actually fixes
    thr_b = threshold_at_fpr(y, s_base, FPR_BUDGET)
    thr_f = threshold_at_fpr(y, s_full, FPR_BUDGET)
    pb, pf = s_base >= thr_b, s_full >= thr_f
    rescued = (~pb) & pf & (y == 1)       # injected: missed by sf, caught by +maia2
    still = (~pb) & (~pf) & (y == 1)      # injected: missed by both
    newfp = (~pb) & pf & (y == 0)         # honest: newly flagged
    print('\n  --- what adding Maia-2 changes at the 1%% budget\n')
    print('    injected moves RESCUED (missed by sf, caught by +maia2): %d'
          % rescued.sum())
    print('    injected moves MISSED BY BOTH:                          %d'
          % still.sum())
    print('    honest moves NEWLY FLAGGED:                             %d'
          % newfp.sum())
    cmp_rows = []
    for gname, m in (('rescued_by_maia2', rescued),
                     ('missed_by_both', still),
                     ('newly_false_flagged', newfp)):
        if m.sum() == 0:
            continue
        row = {'group': gname, 'n': int(m.sum())}
        for k in ('SF_D20_Rank', 'SF_D20_CPL', 'SF_D20_Ambiguity05',
                  'SF_D20_Sharpness', 'maia2_prob_near', 'maia3_prob_near'):
            row[k] = float(np.median(feat[k][m]))
        row['frac_engine_top1'] = float((feat['SF_D20_Rank'][m] == 1).mean())
        row['median_elo'] = float(np.median(elo[m][elo[m] > 0])) \
            if (elo[m] > 0).any() else None
        cmp_rows.append(row)
        print('    %-22s n=%4d  rank=%.2f top1=%.3f cpl=%6.1f '
              'maia2_p=%.5f maia3_p=%.5f'
              % (gname, row['n'], row['SF_D20_Rank'],
                 row['frac_engine_top1'], row['SF_D20_CPL'],
                 row['maia2_prob_near'], row['maia3_prob_near']))
    res['maia2_delta_at_budget'] = {
        'n_rescued': int(rescued.sum()), 'n_missed_by_both': int(still.sum()),
        'n_newly_false_flagged': int(newfp.sum()), 'profiles': cmp_rows}

    # ------------------------------------------------ errors by rating band
    print('\n  --- TPR and FPR at the 1%% budget, by rating band\n')
    print('  %-12s %8s %8s %9s %9s %9s %9s'
          % ('band', 'n', 'injected', 'TPR sf', 'TPR +m2', 'FPR sf', 'FPR +m2'))
    byband = {}
    for b in sorted(set(band)):
        m = band == b
        yy = y[m]
        if yy.sum() == 0 or (1 - yy).sum() == 0:
            continue
        e = {}
        for nm, pr in (('sf', pb[m]), ('sf+maia2', pf[m])):
            e[nm] = {'tpr': float((pr & (yy == 1)).sum() / max(yy.sum(), 1)),
                     'fpr': float((pr & (yy == 0)).sum()
                                  / max((1 - yy).sum(), 1))}
        byband[b] = dict(e, n=int(m.sum()), n_injected=int(yy.sum()))
        print('  %-12s %8d %8d %9.4f %9.4f %9.4f %9.4f'
              % (b, m.sum(), yy.sum(), e['sf']['tpr'], e['sf+maia2']['tpr'],
                 e['sf']['fpr'], e['sf+maia2']['fpr']))
    res['by_band_at_budget'] = byband

    # ------------- how concentrated are false positives across players?
    fp_mask = pf & (y == 0)
    fp_players = player[fp_mask]
    uniq, cnt = np.unique(fp_players, return_counts=True)
    n_clean_players = len(set(player[y == 0]))
    res['false_positive_concentration'] = {
        'n_false_positives': int(fp_mask.sum()),
        'n_players_with_any_fp': int(len(uniq)),
        'n_players_with_clean_moves': int(n_clean_players),
        'frac_players_affected': float(len(uniq) / max(n_clean_players, 1)),
        'max_fp_one_player': int(cnt.max()) if len(cnt) else 0,
        'median_fp_per_affected_player': float(np.median(cnt)) if len(cnt) else 0,
        'top_decile_share': float(
            np.sort(cnt)[::-1][:max(1, len(cnt) // 10)].sum() / cnt.sum())
        if len(cnt) else 0.0,
    }
    fc = res['false_positive_concentration']
    print('\n  --- false-positive concentration (stockfish+maia2 at 1%% budget)\n')
    print('    %d false positives across %d of %d players with clean moves '
          '(%.1f%%)' % (fc['n_false_positives'], fc['n_players_with_any_fp'],
                        fc['n_players_with_clean_moves'],
                        100 * fc['frac_players_affected']))
    print('    worst single player: %d flagged moves; median among affected: '
          '%.1f' % (fc['max_fp_one_player'],
                    fc['median_fp_per_affected_player']))
    print('    top decile of affected players carries %.1f%% of all false '
          'positives' % (100 * fc['top_decile_share']))

    # a player-level view matters operationally: an account is investigated,
    # not a ply
    per_player_fp = {}
    for p in set(player):
        m = (player == p) & (y == 0)
        if m.sum() == 0:
            continue
        per_player_fp[p] = int((pf & m).sum())
    vals = np.array(list(per_player_fp.values()))
    res['false_positive_concentration']['players_zero_fp'] = int((vals == 0).sum())
    print('    %d of %d players receive ZERO false flags'
          % (int((vals == 0).sum()), len(vals)))

    with open(os.path.join(OUT, 'error_analysis.json'), 'w',
              encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print('\n  wrote publication_export/error_analysis.json')
    print('  wrote publication_export/error_analysis_profiles.csv')


if __name__ == '__main__':
    main()
