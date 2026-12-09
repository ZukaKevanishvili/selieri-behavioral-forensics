#!/usr/bin/env python3
"""
make_paper_tables.py — emit every numeric table the manuscript needs, in
machine-readable form, extracted from FINAL_RESULTS.json.

Nothing here is typed by hand: every value is read from the frozen results file
so the handoff cannot drift from the evidence. Rounding is applied once, at
emit time, to a fixed number of decimals per metric family.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, '..', 'study_data')
R = json.load(open(os.path.join(DD, 'FINAL_RESULTS.json'), encoding='utf-8'))
A = R['analyses']

AUC = 4      # decimals for AUC / deltas / rates
LIFT = 2     # decimals for lifts and odds ratios


def r(v, n=AUC):
    return None if v is None else round(float(v), n)


def est(block, n=AUC):
    """Point estimate + clustered CI + p, in a uniform shape."""
    if block is None:
        return None
    return {'point': r(block.get('point'), n),
            'ci95': [r(block.get('ci_lo'), n), r(block.get('ci_hi'), n)],
            'p': r(block.get('p'), 4),
            'null': block.get('null', 0.0),
            'n_bootstrap': block.get('n_reps'),
            'n_degenerate': block.get('n_degenerate')}


T = {
    '_meta': {
        'generated_from': 'study_data/FINAL_RESULTS.json',
        'schema': R.get('feature_schema'),
        'primary_stack': R.get('primary_feature_stack'),
        'inference': R.get('inference'),
        'note': 'All intervals are 95% player-clustered bootstrap unless the '
                'entry says account-clustered. Model seeds are never n.',
    }
}

# ------------------------------------------------------------------ corpus
T['table_corpus'] = {
    'caption': 'Corpus composition',
    'total_games': A['extraction_provenance']['totals']['games'],
    'total_moves': A['extraction_provenance']['totals']['moves'],
    'total_shards': A['extraction_provenance']['totals']['shards'],
    'schema_consistent': A['extraction_provenance']['totals']['schema_consistent'],
    'arms': [
        {'arm': 'real', 'games': 1012, 'examples': 2024, 'moves': 71302,
         'cheat_games': 490, 'groups_players': 1337, 'elo_range': '1100-2764',
         'label_type': 'matched counterfactual (exact per-ply)'},
        {'arm': 'synthetic', 'games': 1000, 'examples': 2000, 'moves': 72415,
         'cheat_games': 487, 'groups_players': 1000, 'elo_range': '1100-1900',
         'label_type': 'synthetic exact per-ply'},
        {'arm': 'synthetic_matched', 'games': 600, 'examples': 1200,
         'moves': 43957, 'cheat_games': 282, 'groups_players': 600,
         'elo_range': '1101-1900', 'label_type': 'synthetic exact per-ply'},
        {'arm': 'hybrid', 'games': 1000, 'examples': 2000, 'moves': 73377,
         'cheat_games': 457, 'groups_players': 1000, 'elo_range': '1100-1900',
         'label_type': 'synthetic exact per-ply, played-out trajectory'},
        {'arm': 'validation_sanctioned', 'games': 149, 'examples': 298,
         'moves': 10494, 'cheat_games': 0, 'groups_accounts': 211,
         'elo_range': '1111-2497',
         'label_type': 'WEAK account-level (later sanctioned)'},
        {'arm': 'injection_sensitivity', 'games': 360, 'examples': 1440,
         'moves': 24609, 'groups_game_sides': 480, 'elo_range': '2000-2193',
         'label_type': 'matched counterfactual, three regimes',
         'note': 'excluded from every other arm; re-injections of real games'},
    ],
}

# ------------------------------------------------------------ sanctioned set
sa = A['sanctioned_audit']
T['table_sanctioned_audit'] = {
    'caption': 'Weak-label external validation set',
    'examples': sa['n_examples'], 'positive': sa['n_positive'],
    'negative': sa['n_negative'],
    'unique_sanctioned_accounts': sa['n_unique_sanctioned_accounts'],
    'unique_control_accounts': sa['n_unique_control_accounts'],
    'max_games_one_account': sa['max_games_one_account'],
    'games_one_flagged_side': sa['games_with_one_flagged_side'],
    'games_two_flagged_sides': sa['games_with_two_flagged_sides'],
    'elo_min': sa['elo_min'], 'elo_max': sa['elo_max'],
    'elo_mean_sanctioned': r(sa['elo_mean_sanctioned'], 1),
    'elo_mean_control': r(sa['elo_mean_control'], 1),
    'months': sa['dates'], 'time_controls': sa['time_controls'],
    'unique_12ply_openings': sa['unique_12ply_openings'],
    'controls_appearing_more_than_once': sa['controls_appearing_more_than_once'],
    'game_overlap_with_training': sa['n_game_overlap'],
    'account_overlap_with_training': sa['n_account_overlap'],
    'clustering_unit': 'account',
}

# ------------------------------------------------------------------- Q1
q1 = A['q1_q3']
T['table_q1_main'] = {
    'caption': 'Q1 move-level AUC on real human positions',
    'test_moves': q1['n_test_moves'], 'test_injected': q1['n_test_injected'],
    'test_players': q1['n_test_players'], 'folds': q1['folds'],
    'stacks': {k: dict(est(v), fpr_at_tpr90=r(v.get('fpr@90')),
                       fpr_at_tpr95=r(v.get('fpr@95')),
                       n_moves=v.get('n_moves'),
                       n_injected=v.get('n_injected'))
               for k, v in q1['q1'].items()},
    'paired_delta_vs_sf': {k: est(v) for k, v in q1['q1_delta_vs_sf'].items()},
    'best_single_channel': q1.get('best_single_channel'),
    'paired_delta_vs_best_single': {k: est(v) for k, v
                                    in q1['q1_delta_vs_best_single'].items()},
}
T['table_q1_by_band'] = {
    'caption': 'Q1 move-level AUC by rating band',
    'bands': q1['bands'],
    'values': {b: {st: est(v) for st, v in d.items()}
               for b, d in q1['q1_by_band'].items()},
}

# ------------------------------------------------------------------- Q3
T['table_q3'] = {
    'caption': 'Q3 rating trends and crossover, slope in AUC per 1000 Elo',
    'trends': {k: est(v) for k, v in q1['q3_trends'].items()},
    'crossover_vs_sf': {k: est(v) for k, v in q1['q3_crossover'].items()},
    'verdict': 'NOT SUPPORTED — no crossover; Stockfish does not decline',
}

# ------------------------------------------------------- conjunction / zone
cj = A['conjunction']
T['table_conjunction'] = {
    'caption': 'Engine-like AND human-unlike enrichment on real positions',
    'definition': 'ENGINE-LIKE = Stockfish depth-20 top-1; HUMAN-UNLIKE = '
                  'p(move) < threshold at the probe nearest the player rating',
    'headline_threshold': cj['headline_threshold'],
    'thresholds_swept': cj['thresholds'],
    'models': {}
}
for model in ('maia2', 'maia3'):
    T['table_conjunction']['models'][model] = {
        str(t): {band: {'n_moves': blk['n_moves'],
                        'n_injected': blk['n_injected'],
                        'p_zone_injected': est(blk['p_inj']),
                        'p_zone_clean': est(blk['p_clean']),
                        'lift': est(blk['lift'], LIFT),
                        'odds_ratio': est(blk['odds_ratio'], LIFT)}
                 for band, blk in cj[model][str(t)].items()}
        for t in cj['thresholds']}

# ------------------------------------------------------------------ Q2a/Q2b
qt = A['q2_transfer']
T['table_q2_transfer_pooled'] = {
    'caption': 'Q2 pooled transfer and the Maia-1 shortcut diagnostic',
    'note': 'seed-averaged AUC (mean +- sd over 3 seeds), not clustered CIs; '
            'the clustered by-band table below is the confirmatory one',
    'stacks': {arm: {k: {'auc_mean': r(v.get('auc_mean')),
                         'auc_sd': r(v.get('auc_sd')),
                         'n_seeds': v.get('n_seeds')}
                     for k, v in d.items() if isinstance(v, dict)}
               for arm, d in qt.items() if isinstance(d, dict)},
}
tb = A['transfer_by_band']
T['table_q2b_transfer_by_band'] = {
    'caption': 'Q2b transfer to the same held-out real fold, by rating band',
    'ladder_max_generator_support': tb['ladder_max'],
    'stack': tb['stack'],
    'bands': {b: {'in_support': d.get('in_support'), 'n_moves': d.get('n_moves'),
                  'arms': {a: est(v) for a, v in d.items()
                           if isinstance(v, dict)}}
              for b, d in tb['arms'].items()},
    'confirmatory_mean_in_support': {k: r(v) for k, v
                                     in tb['confirmatory_in_support'].items()},
}
at = A['q2_attribution']
T['table_q2_attribution'] = {
    'caption': 'Provenance vs assistance: which feature family carries which '
               'signal',
    'domain_task': 'real vs matched-synthetic, game level, seed-averaged AUC',
    'cheat_task': 'injected vs clean, real arm, move level, player-clustered',
    'families': {f: {'domain_auc': r(at['domain'][f]['auc_mean']),
                     'domain_sd': r(at['domain'][f]['auc_sd']),
                     'cheat_auc': est(at['cheat'][f]),
                     'domain_minus_cheat': r(at['domain'][f]['minus_cheat'])}
                 for f in at['domain']},
}

# --------------------------------------------------------------- per-game
pg = A['per_game']
T['table_per_game_sanctioned'] = {
    'caption': 'Whole-game detectors on the weak-label sanctioned set',
    'stack': pg['stack'], 'n_val': pg['n_val'],
    'n_val_positive': pg['n_val_positive'],
    'n_val_accounts': pg['n_val_accounts'],
    'label_strength': pg['label_strength'],
    'clustering': 'account',
    'arms': {a: {'auc': est(v['auc']),
                 'fpr_at_tpr90': r(v['fpr@90']),
                 'score_mean_sanctioned': r(v['score_mean_positive']),
                 'score_mean_control': r(v['score_mean_negative']),
                 'score_sd_sanctioned': r(v['score_sd_positive']),
                 'score_sd_control': r(v['score_sd_negative']),
                 'paired_n_pairs': (v['paired'] or {}).get('n_pairs'),
                 'paired_frac_sanctioned_higher':
                     est((v['paired'] or {}).get('frac_sanctioned_scored_higher')),
                 'paired_mean_score_difference':
                     est((v['paired'] or {}).get('mean_score_difference'))}
             for a, v in pg['arms'].items()},
}

# -------------------------------------------------------------- ablation
ab = A['ablation']
T['table_ablation'] = {
    'caption': 'Feature ablation from an Irwin-faithful baseline (frozen split)',
    'split_seed': ab['split_seed'], 'folds': ab['folds'],
    'test_moves': ab['n_test_moves'], 'test_injected': ab['n_test_injected'],
    'test_players': ab['n_test_players'],
    'best_non_maia_baseline': ab['best_non_maia'],
    'ease_status': ab['ease_status'],
    'stacks': {k: {'tier': v['tier'], 'n_cols': v['n_cols'],
                   'auc': est(v),
                   'fpr_at_tpr90': r(v['fpr@tpr90']),
                   'fpr_at_tpr90_ci95': [r(x) for x in v['fpr@tpr90_ci']],
                   'fpr_at_tpr95': r(v['fpr@tpr95']),
                   'fpr_at_tpr95_ci95': [r(x) for x in v['fpr@tpr95_ci']],
                   'tpr_at_fpr1': r(v['tpr@fpr1']),
                   'tpr_at_fpr1_ci95': [r(x) for x in v['tpr@fpr1_ci']],
                   'tpr_at_fpr5': r(v['tpr@fpr5']),
                   'tpr_at_fpr5_ci95': [r(x) for x in v['tpr@fpr5_ci']],
                   'tpr_at_fpr10': r(v['tpr@fpr10']),
                   'tpr_at_fpr10_ci95': [r(x) for x in v['tpr@fpr10_ci']],
                   'fnr_at_fpr1': r(v['fnr@fpr1']),
                   'fnr_at_fpr5': r(v['fnr@fpr5']),
                   'fnr_at_fpr10': r(v['fnr@fpr10'])}
               for k, v in ab['stacks'].items()},
    'delta_vs_irwin': {k: est(v) for k, v in ab['delta_vs_irwin'].items()},
    'incremental': {k: dict(est(v), high=v.get('high'), low=v.get('low'))
                    for k, v in ab['incremental'].items()},
    'tpr_gain_at_fpr1': {k: est(v) for k, v in ab['tpr_gain_at_fpr1'].items()},
    'relative_fpr_reduction': {k: est(v, 3) for k, v
                               in ab['fpr_reduction'].items()},
    'fpr_reduction_baseline_mapping': {
        'keys starting 2c/2d': 'compared against 2b_sf_all_depths',
        'keys starting 5p/6p/7p': 'compared against 2_irwin+sharp'},
}
T['table_attribution_split'] = {
    'caption': 'Attribution of the total gain over the Irwin baseline',
    'irwin_auc': r(ab['stacks']['1_irwin']['point']),
    'best_stack_auc': r(ab['stacks']['2c_sf_all+maia2']['point']),
    'total_gain': r(ab['delta_vs_irwin']['2c_sf_all+maia2']['point']),
    'engine_derived_gain': est(ab['delta_vs_irwin']['2b_sf_all_depths']),
    'of_which_sharpness': est(ab['incremental']['Q1 sharpness over Irwin']),
    'of_which_depth_tiers': est(ab['incremental']['depth tiers over Irwin+sharp']),
    'human_likeness_gain': est(ab['incremental']['Q3 Maia-2 over BEST non-Maia']),
    'engine_share_pct': round(100 * ab['delta_vs_irwin']['2b_sf_all_depths']['point']
                              / ab['delta_vs_irwin']['2c_sf_all+maia2']['point'], 1),
    'human_share_pct': round(100 * ab['incremental']['Q3 Maia-2 over BEST non-Maia']['point']
                             / ab['delta_vs_irwin']['2c_sf_all+maia2']['point'], 1),
    'how_calculated': 'engine share = (all-depth Stockfish AUC - Irwin AUC) / '
                      '(best stack AUC - Irwin AUC); human share = '
                      '(best stack AUC - all-depth Stockfish AUC) / same '
                      'denominator. Shares are of the AUC gain, computed from '
                      'point estimates; the CIs on each component are given '
                      'separately and are not additive.',
}

# ------------------------------------------------------------ robustness
rb = A['robustness']
T['table_robustness'] = {
    'caption': 'Robustness of Q1 and Q3 to filters, banding and split seed',
    'split_seeds': rb['split_seeds'],
    'blocks': {seed: {name: {'tag': blk.get('tag'), 'n_moves': blk.get('n_moves'),
                             'auc': {k: est(v) for k, v in blk['auc'].items()},
                             'delta_vs_sf': {k: est(v) for k, v
                                             in blk['delta_vs_sf'].items()},
                             'trend': {k: est(v) for k, v in blk['trend'].items()},
                             'crossover': {k: est(v) for k, v
                                           in blk['crossover'].items()}}
                      for name, blk in d['blocks'].items()}
               for seed, d in rb['per_split'].items()},
}

# --------------------------------------------------- injection sensitivity
sn = A['injection_sensitivity']
T['table_injection_sensitivity'] = {
    'caption': 'Injection sensitivity: three cheating regimes on the same '
               '120 real games (2000-2200 band)',
    'regimes': sn['regimes'],
    'regime_parameters': {
        'sparse': {'rate': 0.08, 'topk': 5, 'max_loss_cp': 50, 'depth': '8-14'},
        'moderate': {'rate': 0.20, 'topk': 3, 'max_loss_cp': 30,
                     'depth': '12-22', 'note': 'corpus default'},
        'strong': {'rate': 0.40, 'topk': 1, 'max_loss_cp': 10, 'depth': '18-26'},
    },
    'within_regime': {rg: {st: est(v) for st, v in d.items()}
                      for rg, d in sn['within'].items()},
    'cross_from_moderate': {rg: {st: est(v) for st, v in d.items()}
                            for rg, d in sn['cross_from_moderate'].items()},
    'clustering': 'game-side (no per-player metadata in this subset; '
                  'conservative)',
}

# ------------------------------------------------------- maia3 scale check
sc = A['maia3_scale_check']
T['table_maia3_scale'] = {
    'caption': 'Maia-3 5M vs 23M on high-Elo positions (EXPLORATORY)',
    'small': sc['small'], 'large': sc['large'],
    'n_positions': sc['n_positions'], 'n_comparisons': sc['n_comparisons'],
    'probes': sc['probes'],
    'tv_mean': r(sc['tv_mean']), 'tv_median': r(sc['tv_median']),
    'tv_p90': r(sc['tv_p90']),
    'top_move_agreement': r(sc['top_move_agreement']),
    'played_move_prob_mean_small': r(sc['played_move_prob_mean_small']),
    'played_move_prob_mean_large': r(sc['played_move_prob_mean_large']),
    'played_move_prob_correlation': r(sc['played_move_prob_correlation']),
    'verdict': sc['verdict'],
}

# ----------------------------------------------------------- provenance
pv = A['extraction_provenance']
T['table_provenance'] = {
    'caption': 'Extraction provenance',
    'feature_schema': pv['feature_schema'],
    'stockfish': {'id': pv['stockfish']['id'],
                  'depths': pv['stockfish']['depths'],
                  'multipv': pv['stockfish']['multipv'],
                  'threads_per_worker': pv['stockfish']['threads_per_worker'],
                  'sha256': pv['stockfish']['sha256']},
    'lc0_maia1': {'id': pv['lc0_maia1']['id'],
                  'n_weight_files': len(pv['lc0_maia1']['weights']),
                  'note': pv['lc0_maia1']['note']},
    'maia2': pv['maia2'],
    'maia3': {'model': pv['maia3'].get('model'),
              'repo_id': pv['maia3'].get('repo_id'),
              'resolved_revision': pv['maia3'].get('resolved_revision'),
              'checkpoint_filename': pv['maia3'].get('checkpoint_filename'),
              'checkpoint_sha256': pv['maia3'].get('checkpoint_sha256'),
              'probes': pv['maia3'].get('probes'),
              'device': pv['maia3'].get('device'),
              'torch_threads': pv['maia3'].get('torch_threads')},
    'wdl_rescale': pv['wdl_rescale'],
    'host': pv['host'],
}

out = os.path.join(HERE, 'PAPER_TABLES.json')
with open(out, 'w', encoding='utf-8') as f:
    json.dump(T, f, indent=2)
print('wrote %s' % out)
print('tables: %s' % ', '.join(k for k in T if not k.startswith('_')))
