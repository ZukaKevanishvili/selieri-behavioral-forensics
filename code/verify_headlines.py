"""Verify every headline number in the prose against FINAL_RESULTS.json."""
import json
import os

D = r'C:\Users\Zura\Desktop\Selieri\study_data'
R = json.load(open(os.path.join(D, 'FINAL_RESULTS.json'), encoding='utf-8'))
A = R['analyses']
ab = A['ablation']
ok = True
rows = []


def add(name, got, want, tol=0.006):
    global ok
    good = got is not None and abs(got - want) <= tol * max(1.0, abs(want))
    ok &= good
    rows.append((name, got, want, good))


q1 = A['q1_q3']['q1']
add('Q1 sf AUC', q1['sf']['point'], 0.9526)
add('Q1 sf+maia2 AUC', q1['sf+maia2']['point'], 0.9681)
add('Q1 sf+maia2 delta', A['q1_q3']['q1_delta_vs_sf']['sf+maia2']['point'], 0.0155)
add('Q1 sf+maia3 delta', A['q1_q3']['q1_delta_vs_sf']['sf+maia3']['point'], 0.0132)
add('Q1 clean delta p', A['q1_q3']['q1_delta_vs_sf']['clean']['p'], 0.094, tol=0.02)
add('Q3 sf trend', A['q1_q3']['q3_trends']['sf']['point'], -0.0118)
add('Q3 sf trend p', A['q1_q3']['q3_trends']['sf']['p'], 0.531, tol=0.02)
add('Q3 maia3 trend', A['q1_q3']['q3_trends']['maia3']['point'], -0.1006)
add('Q3 crossover sf+maia2 p',
    A['q1_q3']['q3_crossover']['sf+maia2']['p'], 0.589, tol=0.02)

add('ablation irwin AUC', ab['stacks']['1_irwin']['point'], 0.9342)
add('ablation irwin+sharp AUC', ab['stacks']['2_irwin+sharp']['point'], 0.9465)
add('ablation sf_all AUC', ab['stacks']['2b_sf_all_depths']['point'], 0.9526)
add('ablation sf_all+maia2 AUC', ab['stacks']['2c_sf_all+maia2']['point'], 0.9681)
add('ablation sf_all+maia3 AUC', ab['stacks']['2d_sf_all+maia3']['point'], 0.9658)
add('sharpness gain', ab['incremental']['Q1 sharpness over Irwin']['point'], 0.0123)
add('depth-tier gain', ab['incremental']['depth tiers over Irwin+sharp']['point'], 0.0061)
add('maia2 over best non-maia',
    ab['incremental']['Q3 Maia-2 over BEST non-Maia']['point'], 0.0155)
add('maia3 over best non-maia',
    ab['incremental']['Q4 Maia-3 over BEST non-Maia']['point'], 0.0132)
add('ease gain',
    ab['incremental']['Q2 Ease over Irwin+sharp (EXPLORATORY)']['point'], -0.0036)
add('engine-derived total',
    ab['delta_vs_irwin']['2b_sf_all_depths']['point'], 0.0184)
add('TPR@1% irwin', ab['stacks']['1_irwin']['tpr@fpr1'], 0.1871)
add('TPR@1% sf_all', ab['stacks']['2b_sf_all_depths']['tpr@fpr1'], 0.2515)
add('TPR@1% sf_all+maia2', ab['stacks']['2c_sf_all+maia2']['tpr@fpr1'], 0.4447)
g = ab['tpr_gain_at_fpr1']['2c_sf_all+maia2 vs 2b_sf_all_depths']
add('TPR gain @1% FPR (maia2)', g['point'], 0.193)
add('TPR gain @1% CI lo', g['ci_lo'], 0.116)
add('TPR gain @1% CI hi', g['ci_hi'], 0.265)
f90 = ab['fpr_reduction']['2c_sf_all+maia2@tpr90']
add('FPR red @90 p', f90['p'], 0.085, tol=0.02)
f95 = ab['fpr_reduction']['2c_sf_all+maia2@tpr95']
add('FPR red @95', f95['point'], 0.251)
add('FPR red @95 p', f95['p'], 0.034, tol=0.02)

tb = A['transfer_by_band']['confirmatory_in_support']
add('synthetic in-support', tb['synthetic'], 0.9658)
add('real in-support', tb['real'], 0.9600)
add('hybrid in-support', tb['hybrid'], 0.8368)
add('Q2a separability', A['q2_transfer']['clean']['matched_vs_real_domain']['auc_mean'], 0.9690)
add('synth->real clean', A['q2_transfer']['clean']['synth_to_real']['auc_mean'], 0.9023)
add('synth->real maia1', A['q2_transfer']['sf+maia1']['synth_to_real']['auc_mean'], 0.6849)
add('synth->real clean+maia1',
    A['q2_transfer']['clean+maia1']['synth_to_real']['auc_mean'], 0.6698)

pg = A['per_game']['arms']
add('hybrid->val AUC', pg['hybrid']['auc']['point'], 0.6486)
add('hybrid->val paired',
    pg['hybrid']['paired']['frac_sanctioned_scored_higher']['point'], 0.632)
add('synthetic->val AUC', pg['synthetic']['auc']['point'], 0.5730)
add('synthetic->val p', pg['synthetic']['auc']['p'], 0.066, tol=0.02)

cj = A['conjunction']['maia3']['0.1']
add('maia3 pooled lift', cj['pooled']['lift']['point'], 12.37)
add('maia3 top-band lift', cj['2200-2600']['lift']['point'], 8.91)

at = A['q2_attribution']
add('attrib sf D-C', at['domain']['sf']['minus_cheat'], -0.0395)
add('attrib maia2 D-C', at['domain']['maia2']['minus_cheat'], 0.1195)

sc = A['maia3_scale_check']
add('maia3 scale corr', sc['played_move_prob_correlation'], 0.9508)
add('maia3 top-move agree', sc['top_move_agreement'], 0.796)

print('  %-30s %12s %12s' % ('quantity', 'json', 'prose'))
print('  ' + '-' * 58)
for name, got, want, good in rows:
    print('  %-30s %12.4f %12.4f %s'
          % (name, got if got is not None else float('nan'), want,
             '' if good else '   MISMATCH'))
print()
print('  %d checks, %s' % (len(rows), 'ALL CONSISTENT' if ok else 'MISMATCHES'))
raise SystemExit(0 if ok else 1)
