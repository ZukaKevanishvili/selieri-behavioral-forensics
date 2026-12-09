#!/usr/bin/env python3
"""
export_post_review_data.py — figure inputs for the post-review results.

NO RETRAINING. Everything is read from results already on disk. As with the
first export, the three data kinds are kept distinct and labelled:

  A. SAVED MODEL PREDICTIONS — per-ply scores written to disk by the run.
     Only the architecture-robustness experiment retained these.
  B. FROZEN AGGREGATES — where predictions were not retained, the final
     numbers are copied verbatim from the result JSONs.
  C. DERIVED CURVES — ROC / partial-ROC points computed from (A) by a
     deterministic transform, with no model involved.

Writes to publication_export/post_review/.
"""

import csv
import hashlib
import json
import os

import numpy as np
from sklearn.metrics import roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, '..', 'study_data')
OUT = os.path.join(HERE, '..', 'publication_export', 'post_review')
os.makedirs(OUT, exist_ok=True)

written = []


def wcsv(name, rows, header):
    p = os.path.join(OUT, name)
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print('  wrote %-46s %6d rows' % (name, len(rows)))
    written.append(p)


def wjson(name, obj):
    p = os.path.join(OUT, name)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, default=float)
    print('  wrote %-46s' % name)
    written.append(p)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


R = json.load(open(os.path.join(DD, 'REVIEWER_RESULTS.json'), encoding='utf-8'))
S = json.load(open(os.path.join(DD, 'FINAL_shortcut_causal.json'),
                   encoding='utf-8'))
D = json.load(open(os.path.join(DD, 'FINAL_dose_response.json'),
                   encoding='utf-8'))
E = json.load(open(os.path.join(HERE, '..', 'publication_export',
                                'error_analysis.json'), encoding='utf-8'))


def est(b):
    return dict(point=b['point'], ci_lo=b['ci_lo'], ci_hi=b['ci_hi'],
                p=b['p'], null=b.get('null', 0.0))


# ============================================ req 1: architecture (A + C)
print('\n=== req 1 architecture robustness (SAVED PREDICTIONS)\n')
y = np.load(os.path.join(DD, 'arch_labels.npy'))
g = np.load(os.path.join(DD, 'arch_groups.npy'), allow_pickle=True)
combos = {}
for m in ('hist_gradient_boosting', 'mlp'):
    for st in ('sf', 'sf+maia2'):
        combos['%s|%s' % (m, st)] = np.load(
            os.path.join(DD, 'arch_%s_%s_scores.npy' % (m, st)))
print('  %d test plies, %d clusters, %d model/stack combinations'
      % (len(y), len(set(g)), len(combos)))

rows = []
for i in range(len(y)):
    rows.append([i, hashlib.sha1(('selieri:P:' + str(g[i])).encode())
                 .hexdigest()[:10], int(y[i])]
                + ['%.6f' % combos[k][i] for k in combos])
wcsv('r1_architecture_per_ply_predictions.csv', rows,
     ['row', 'player_id', 'true_label']
     + ['score_' + k.replace('|', '__') for k in combos])

# ROC points, thinned to keep the file plottable
roc_rows = []
for k, s in combos.items():
    fpr, tpr, thr = roc_curve(y, s)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 400).astype(int))
    for j in keep:
        roc_rows.append([k.split('|')[0], k.split('|')[1],
                         '%.6f' % fpr[j], '%.6f' % tpr[j],
                         '%.6f' % thr[j] if np.isfinite(thr[j]) else ''])
wcsv('r1_architecture_roc_points.csv', roc_rows,
     ['classifier', 'stack', 'fpr', 'tpr', 'threshold'])
wjson('r1_architecture_summary.json', {
    'kind': 'frozen aggregate + saved predictions',
    'note': 'per-ply models have NO sequence context; magnitudes are not '
            'comparable to the BiLSTM, only direction and significance',
    'models': {m: {st: est(R['arch'][m][st]) for st in ('sf', 'sf+maia2')}
               for m in ('hist_gradient_boosting', 'mlp')},
    'paired_delta': {m: est(R['arch']['paired_delta'][m])
                     for m in ('hist_gradient_boosting', 'mlp')},
    'bilstm_reference': {'point': 0.0155, 'ci_lo': 0.0064, 'ci_hi': 0.0260,
                         'p': 0.001,
                         'source': 'FINAL_RESULTS.json q1_q3.q1_delta_vs_sf'},
    'clustering_unit': 'player', 'n_plies': int(len(y)),
    'n_clusters': int(len(set(g)))})

# ============================================== req 2: non-inferiority (B)
print('\n=== req 2 non-inferiority (AGGREGATE — predictions not retained)\n')
rows = []
for scope in ('in_support', 'all_bands'):
    b = R['noninf'][scope]
    rows.append([scope, round(b['auc_synthetic'], 6), round(b['auc_real'], 6),
                 round(b['point'], 6), round(b['ci_lo'], 6),
                 round(b['ci_hi'], 6), round(b['p'], 6),
                 round(b['one_sided_95_lower_bound'], 6),
                 R['noninf']['margin'], b['non_inferior_at_margin'],
                 b['equivalent_two_sided']])
wcsv('r2_noninferiority.csv', rows,
     ['scope', 'auc_synthetic', 'auc_real', 'paired_difference', 'ci_lo',
      'ci_hi', 'p', 'one_sided_95_lower_bound', 'predefined_margin',
      'non_inferior', 'two_sided_equivalent'])
wjson('r2_noninferiority.json', {
    'kind': 'frozen aggregate',
    'predefined_margin': R['noninf']['margin'],
    'margin_rationale': 'smaller than every effect the study calls meaningful '
                        '(sharpness +0.0123, Maia-3 +0.0132, Maia-2 +0.0155); '
                        'fixed before the test was computed, but AFTER the '
                        'original study — a predefined margin in a post-hoc '
                        'analysis, not a pre-registered one',
    'n_in_support_plies': R['noninf']['n_in_support_plies'],
    'clustering_unit': 'player',
    'scopes': {s: est(R['noninf'][s]) for s in ('in_support', 'all_bands')}})

# =============================================== req 3: attribution CI (B)
print('\n=== req 3 attribution CIs (AGGREGATE)\n')
rows = []
for fam, b in R['attrib_ci']['families'].items():
    rows.append([fam, round(b['domain_auc'], 6), round(b['domain_ci'][0], 6),
                 round(b['domain_ci'][1], 6), round(b['cheat_auc'], 6),
                 round(b['cheat_ci'][0], 6), round(b['cheat_ci'][1], 6),
                 round(b['point'], 6), round(b['ci_lo'], 6),
                 round(b['ci_hi'], 6), round(b['p'], 6)])
wcsv('r3_attribution_domain_cheat.csv', rows,
     ['family', 'domain_auc', 'domain_ci_lo', 'domain_ci_hi', 'cheat_auc',
      'cheat_ci_lo', 'cheat_ci_hi', 'domain_minus_cheat', 'dmc_ci_lo',
      'dmc_ci_hi', 'dmc_p'])
wjson('r3_attribution_domain_cheat.json', {
    'kind': 'frozen aggregate',
    'method': 'joint clustered bootstrap over the union of groups; the DOMAIN '
              'and CHEAT tasks share real games and are NOT independent, so '
              'bootstrapping separately and subtracting would be invalid',
    'clustering_unit': 'player (union of real players and synthetic game '
                       'groups)',
    'families': R['attrib_ci']['families']})

# ============================================= req 4: causal shortcut (B)
print('\n=== req 4 causal shortcut ablation (AGGREGATE)\n')
rows = []
for agg in ('example_level', 'move_level'):
    blk = S['aggregations'][agg]
    for st in ('clean', 'clean+maia1_all', 'clean+maia1_nonleaking'):
        b = blk[st]
        rows.append([agg, st, b['n_cols'], b['n_units'], b['n_positive'],
                     round(b['point'], 6), round(b['ci_lo'], 6),
                     round(b['ci_hi'], 6)])
wcsv('r4_shortcut_causal_stacks.csv', rows,
     ['aggregation', 'stack', 'n_cols', 'n_units', 'n_positive', 'auc',
      'ci_lo', 'ci_hi'])
rows = []
for agg in ('example_level', 'move_level'):
    for label, b in S['aggregations'][agg]['paired'].items():
        rows.append([agg, label, round(b['point'], 6), round(b['ci_lo'], 6),
                     round(b['ci_hi'], 6), round(b['p'], 6)])
    r = S['aggregations'][agg]['recovery']
    rows.append([agg, 'RECOVERY collapse', round(r['collapse'], 6), '', '', ''])
    rows.append([agg, 'RECOVERY recovered', round(r['recovered'], 6),
                 '', '', ''])
    rows.append([agg, 'RECOVERY fraction',
                 round(r['recovered_fraction'], 6), '', '', ''])
wcsv('r4_shortcut_causal_contrasts.csv', rows,
     ['aggregation', 'contrast', 'value', 'ci_lo', 'ci_hi', 'p'])
wjson('r4_shortcut_causal.json', dict(S, kind='frozen aggregate',
                                      clustering_unit='player'))

# ================================================ req 5: dose-response (B)
print('\n=== req 5 dose-response (AGGREGATE)\n')
rows = []
for tag, v in D['levels'].items():
    rows.append([v['rate'], v['n_examples'], v['n_moves'], v['n_injected'],
                 round(v['injected_frac'], 6),
                 round(v['sf']['point'], 6), round(v['sf']['ci_lo'], 6),
                 round(v['sf']['ci_hi'], 6),
                 round(v['clean']['point'], 6), round(v['clean']['ci_lo'], 6),
                 round(v['clean']['ci_hi'], 6),
                 round(v['clean_minus_sf']['point'], 6),
                 round(v['clean_minus_sf']['ci_lo'], 6),
                 round(v['clean_minus_sf']['ci_hi'], 6),
                 round(v['clean_minus_sf']['p'], 6),
                 round(v['sf']['tpr_at_fpr1'], 6),
                 round(v['clean']['tpr_at_fpr1'], 6),
                 round(v['tpr_gain_at_fpr1'], 6)])
rows.sort(key=lambda r: r[0])
wcsv('r5_dose_response.csv', rows,
     ['assistance_rate', 'n_examples', 'n_moves', 'n_injected',
      'injected_frac', 'sf_auc', 'sf_ci_lo', 'sf_ci_hi', 'clean_auc',
      'clean_ci_lo', 'clean_ci_hi', 'delta', 'delta_ci_lo', 'delta_ci_hi',
      'delta_p', 'sf_tpr_at_fpr1', 'clean_tpr_at_fpr1', 'tpr_gain_at_fpr1'])
wjson('r5_dose_response.json', dict(D, kind='frozen aggregate'))

# ============================================== req 6: error analysis (B)
print('\n=== req 6 error analysis (AGGREGATE; per-ply already exported)\n')
rows = []
for st in ('stockfish_all_depths', 'stockfish_all_depths_plus_maia2'):
    b = E[st]
    rows.append([st, round(b['threshold'], 6), b['tp'], b['fp'], b['fn'],
                 b['tn'], round(b['tpr'], 6), round(b['fpr'], 6),
                 round(b['precision'], 6), round(b['fnr'], 6)])
wcsv('r6_confusion_at_1pct_fpr.csv', rows,
     ['stack', 'threshold', 'tp', 'fp', 'fn', 'tn', 'tpr', 'fpr', 'precision',
      'fnr'])
rows = []
for p in E['maia2_delta_at_budget']['profiles']:
    rows.append([p['group'], p['n'], round(p['SF_D20_Rank'], 4),
                 round(p['frac_engine_top1'], 4), round(p['SF_D20_CPL'], 3),
                 round(p['SF_D20_Ambiguity05'], 4),
                 round(p['SF_D20_Sharpness'], 6),
                 round(p['maia2_prob_near'], 6),
                 round(p['maia3_prob_near'], 6),
                 p['median_elo']])
wcsv('r6_maia2_delta_groups.csv', rows,
     ['group', 'n', 'sf_rank_median', 'frac_engine_top1', 'cpl_median',
      'ambiguity_median', 'sharpness_median', 'maia2_prob_median',
      'maia3_prob_median', 'elo_median'])
rows = []
for b, v in E['by_band_at_budget'].items():
    rows.append([b, v['n'], v['n_injected'], round(v['sf']['tpr'], 6),
                 round(v['sf+maia2']['tpr'], 6), round(v['sf']['fpr'], 6),
                 round(v['sf+maia2']['fpr'], 6)])
rows.sort(key=lambda r: int(r[0].split('-')[0]))
wcsv('r6_by_band_at_1pct_fpr.csv', rows,
     ['rating_band', 'n_plies', 'n_injected', 'tpr_sf', 'tpr_sf_maia2',
      'fpr_sf', 'fpr_sf_maia2'])
wjson('r6_error_analysis.json', dict(E, kind='frozen aggregate',
                                     per_ply_source='publication_export/'
                                                    'q1_per_ply_predictions.csv'))

sums = {os.path.basename(p): sha256(p) for p in written}
wjson('CHECKSUMS.sha256.json', sums)
print('\n  %d files in publication_export/post_review/' % len(written))
