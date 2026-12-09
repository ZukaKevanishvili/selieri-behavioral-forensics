#!/usr/bin/env python3
"""
review2_leela_eval.py — score the Leela-policy re-injection (inject_leela.py)
with the models trained on the frozen split (review2_q1.py), on frozen Q1
test-fold game sides only. Thresholds come from the validation fold of the
same models (R2_Q1_RESULTS.json), so nothing here is tuned on the Leela data.

  python review2_leela_eval.py
"""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import auc_of, move_scores  # noqa: E402
from review2_q1 import rates  # noqa: E402
from selieri_data import FEATURE_GROUPS, _player_index, load_examples  # noqa: E402
from train_eval import BiLSTM  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, '..', 'study_data')
OD = os.path.join(DD, 'review2')
STACKS = ['sf', 'sf+maia2', 'sf+maia3']


def main():
    d = load_examples(os.path.join(OD, 'leela_feat'), 'clean', verbose=True,
                      suffix='_v2')
    players = _player_index(DD)
    test_sides = {tuple(x) for x in json.load(open(os.path.join(OD, 'q1_test_sides.json')))}
    keep = [i for i in range(len(d['X'])) if (d['site'][i], d['side'][i]) in test_sides]
    sub = {}
    for k, v in d.items():
        if k == 'cols':
            sub[k] = v
        elif k in ('X', 'y_move'):
            sub[k] = [v[i] for i in keep]
        else:
            sub[k] = np.array([v[i] for i in keep])
    # group by real account, exactly as in the frozen split
    grp = []
    for s, sd in zip(sub['site'], sub['side']):
        w, b = players[s]
        grp.append('user:' + (w if sd == 'W' else b))
    sub['group'] = np.array(grp, dtype=object)
    ci = {c: i for i, c in enumerate(sub['cols'])}

    q1 = json.load(open(os.path.join(OD, 'R2_Q1_RESULTS.json')))
    frames = {}
    for st in STACKS:
        sel = np.array([ci[c] for c in FEATURE_GROUPS[st]])
        ds = dict(sub)
        ds['X'] = [x[:, sel] for x in sub['X']]
        scores = []
        for s in range(3):
            ck = torch.load(os.path.join(OD, 'models', f'{st}_seed{s}.pt'),
                            weights_only=False)
            assert list(ck['cols']) == list(FEATURE_GROUPS[st])
            m = BiLSTM(len(sel), mode='move')
            m.load_state_dict(ck['state'])
            fr = move_scores(m, ds, np.arange(len(ds['X'])), (ck['mu'], ck['sd']))
            scores.append(fr['score'])
        fr['score'] = np.mean(scores, axis=0)
        frames[st] = fr
    y = frames['sf']['label']
    clus = frames['sf']['player']
    res = {'policy': 'leela t1-256x10-distilled, 400 nodes, top-1, Leela criticality, 20%',
           'n_games': int(len(set(sub['site']))),
           'n_sides': int(len(sub['X'])),
           'n_cheat_sides': int(sub['y_game'].sum()),
           'n_plies': int(len(y)), 'n_injected': int(y.sum()),
           'n_players': int(len(set(clus))),
           'auc': {}, 'delta': {}, 'tpr_at_val_fixed_1pct': {}}
    for st in STACKS:
        s = frames[st]['score']
        f = lambda ix, s=s: auc_of(y[ix], s[ix])
        v, info = C.bootstrap(f, clus, reps=2000, seed=1)
        res['auc'][st] = C.summarise(f(np.arange(len(y))), v, info, st, null=0.5)
        thr = q1['val_fixed']['1pct'][st]['threshold']
        res['tpr_at_val_fixed_1pct'][st] = rates(y, s, thr)
    for st in ('sf+maia2', 'sf+maia3'):
        sa, sb = frames[st]['score'], frames['sf']['score']
        v, info = C.paired_delta(lambda ix: auc_of(y[ix], sa[ix]),
                                 lambda ix: auc_of(y[ix], sb[ix]), clus,
                                 reps=2000, seed=2)
        res['delta'][st] = C.summarise(auc_of(y, sa) - auc_of(y, sb), v, info,
                                       f'{st} - sf (Leela policy)')
        ta = q1['val_fixed']['1pct'][st]['threshold']
        tb = q1['val_fixed']['1pct']['sf']['threshold']
        v, info = C.paired_delta(lambda ix: rates(y[ix], sa[ix], ta)['tpr'],
                                 lambda ix: rates(y[ix], sb[ix], tb)['tpr'],
                                 clus, reps=2000, seed=3)
        pt = rates(y, sa, ta)['tpr'] - rates(y, sb, tb)['tpr']
        res['delta'][f'tpr1_{st}'] = C.summarise(pt, v, info, f'TPR gain {st}')
    for st in STACKS:
        print('  %-9s AUC %s  TPR@val1%% %.4f (FPR %.4f)'
              % (st, C.fmt(res['auc'][st]), res['tpr_at_val_fixed_1pct'][st]['tpr'],
                 res['tpr_at_val_fixed_1pct'][st]['fpr']))
    for k, v in res['delta'].items():
        print('  %s %s' % (k, C.fmt(v)))
    json.dump(res, open(os.path.join(OD, 'R2_leela.json'), 'w'), indent=2, default=float)
    print(json.dumps({k: res[k] for k in ('n_games', 'n_sides', 'n_plies', 'n_injected')}))


if __name__ == '__main__':
    main()
