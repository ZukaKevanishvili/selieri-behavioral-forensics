#!/usr/bin/env python3
"""
review2_temporal.py: out-of-period evaluation for reviewer R3.13.

Real Lichess rapid/classical games from 2026-11, well after the Maia-2 training
window (2013-2023), sampled with the corpus recipe (same five rating bands,
same fetch filters, at most five games per account, accounts closed for a ToS
violation excluded as in the clean real arm), injected with the corpus
injector (inject_cheat.py, identical settings), and scored by the models
trained on the frozen 2017 split (review2_q1.py). Thresholds come from the
2017 validation fold. Nothing is trained or tuned on the new games.

Outputs only under ../study_data/review2/temporal/ and R2_temporal.json.

  python review2_temporal.py
"""
import glob
import json
import os
import subprocess
import sys
import time

import chess.pgn
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DD = os.path.join(HERE, '..', 'study_data')
OD = os.path.join(DD, 'review2')
TD = os.path.join(OD, 'temporal')
FD = os.path.join(TD, 'feat')
MONTH = '2026-11'
BANDS = [(1100, 1300), (1400, 1600), (1700, 1900), (2000, 2200), (2300, 2500)]
N_BAND = 60
NSH = 6
BELOW = 0x00004000
STACKS = ['sf', 'sf+maia2', 'sf+maia3']


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def nlines(p):
    return sum(1 for _ in open(p, encoding='utf-8')) if os.path.isfile(p) else 0


def run(cmd, logf):
    r = subprocess.run(cmd, cwd=HERE, creationflags=BELOW,
                       stdout=open(logf, 'a'), stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f'failed: {cmd}')


def read_pgn(p):
    out = []
    with open(p, encoding='utf-8') as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                return out
            out.append(g)


def stage_data():
    os.makedirs(FD, exist_ok=True)
    lg = os.path.join(TD, 'build.log')
    # 1. fetch
    for lo, hi in BANDS:
        b = f't{lo}_{hi}'
        if not os.path.isfile(os.path.join(TD, b + '_meta.jsonl')):
            log('fetch', b)
            run([sys.executable, 'fetch_lichess.py', '--month', MONTH,
                 '--elo-min', str(lo), '--elo-max', str(hi), '--n', str(N_BAND),
                 '--out', os.path.join(TD, b + '.pgn'), '--max-scan', '20000000'], lg)
    # 2. accounts closed for a ToS violation are excluded, as in the clean real arm
    ban = os.path.join(TD, 'banned.json')
    if not os.path.isfile(ban):
        log('ban check')
        run([sys.executable, 'check_banned.py', '--meta',
             os.path.join(TD, 't*_meta.jsonl'), '--out', ban], lg)
    flagged = set(json.load(open(ban))['flagged'])
    # 3. filter + inject per band (corpus settings, as reinject_real.sh)
    for lo, hi in BANDS:
        b = f't{lo}_{hi}'
        src = os.path.join(TD, b + '_clean.pgn')
        if not os.path.isfile(src):
            gs = read_pgn(os.path.join(TD, b + '.pgn'))
            keep = [g for g in gs if g.headers.get('White', '').lower() not in flagged
                    and g.headers.get('Black', '').lower() not in flagged]
            with open(src, 'w', encoding='utf-8') as f:
                for g in keep:
                    print(g, file=f, end='\n\n')
            log(b, 'kept', len(keep), 'of', len(gs))
        if nlines(os.path.join(TD, b + '_inj_labels.jsonl')) == 0:
            log('inject', b)
            run([sys.executable, 'inject_cheat.py', '--pgn', src, '--out-dir', TD,
                 '--prefix', b + '_inj', '--cheat-frac', '0.5', '--rate', '0.20',
                 '--threads', '3', '--seed', str(lo)], lg)


def stage_extract():
    rows, games = [], []
    for lo, hi in BANDS:
        b = f't{lo}_{hi}_inj'
        lab = [json.loads(l) for l in open(os.path.join(TD, b + '_labels.jsonl'), encoding='utf-8')]
        gs = read_pgn(os.path.join(TD, b + '_games.pgn'))
        assert len(gs) == len(lab), (b, len(gs), len(lab))
        for r, g in zip(lab, gs):
            assert g.headers.get('Site') == r['site']
            rows.append(r)
            games.append(g)
    log('games', len(rows), 'cheat', sum(r['phase'] == 'cheat' for r in rows))
    procs = []
    for k in range(NSH):
        part = list(range(k, len(rows), NSH))
        pre = os.path.join(FD, f'temporal_p{k}')
        if nlines(pre + '_v2_features.jsonl') >= len(part):
            continue
        if not os.path.isfile(pre + '_labels.jsonl'):
            with open(pre + '_games.pgn', 'w', encoding='utf-8') as fp, \
                 open(pre + '_labels.jsonl', 'w', encoding='utf-8') as fl:
                for j, i in enumerate(part):
                    print(games[i], file=fp, end='\n\n')
                    r = dict(rows[i])
                    r['game_id'] = j
                    fl.write(json.dumps(r) + '\n')
        env = dict(os.environ, SELIERI_TORCH_THREADS='1', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1')
        procs.append(subprocess.Popen(
            [sys.executable, 'extract_features.py', '--pgn', pre + '_games.pgn',
             '--labels', pre + '_labels.jsonl', '--out', pre + '_v2_features.jsonl',
             '--threads', '2', '--no-maia1', '--resume'],
            cwd=HERE, env=env, creationflags=BELOW,
            stdout=open(pre + '_extract.log', 'a'), stderr=subprocess.STDOUT))
        log('launched shard', k, len(part), 'games')
    for p in procs:
        p.wait()
    log('extraction done')


def stage_eval():
    import clustered as C
    from final_q1q3 import auc_of, move_scores
    from review2_q1 import rates
    from selieri_data import FEATURE_GROUPS, load_examples
    from train_eval import BiLSTM

    d = load_examples(FD, 'clean', verbose=True, suffix='_v2')
    players = {}
    for p in glob.glob(os.path.join(TD, 't*_meta.jsonl')):
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            players[r['site']] = (r['white'].lower(), r['black'].lower(),
                                  r['white_elo'], r['black_elo'])
    old = set()
    for p in glob.glob(os.path.join(DD, 'real_*_meta.jsonl')):
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            old.update((r['white'].lower(), r['black'].lower()))
    grp = np.array(['user:' + (players[s][0] if sd == 'W' else players[s][1])
                    for s, sd in zip(d['site'], d['side'])], dtype=object)
    d['group'] = grp
    ci = {c: i for i, c in enumerate(d['cols'])}
    q1 = json.load(open(os.path.join(OD, 'R2_Q1_RESULTS.json')))
    frames = {}
    for st in STACKS:
        sel = np.array([ci[c] for c in FEATURE_GROUPS[st]])
        ds = dict(d)
        ds['X'] = [x[:, sel] for x in d['X']]
        sc = []
        for s in range(3):
            ck = torch.load(os.path.join(OD, 'models', f'{st}_seed{s}.pt'),
                            weights_only=False)
            assert list(ck['cols']) == list(FEATURE_GROUPS[st])
            m = BiLSTM(len(sel), mode='move')
            m.load_state_dict(ck['state'])
            fr = move_scores(m, ds, np.arange(len(ds['X'])), (ck['mu'], ck['sd']))
            sc.append(fr['score'])
        fr['score'] = np.mean(sc, axis=0)
        frames[st] = fr
    y = frames['sf']['label']
    clus = frames['sf']['player']
    accounts = {g[5:] for g in grp}
    res = {'month': MONTH, 'bands': BANDS,
           'n_games': int(len(set(d['site']))), 'n_sides': int(len(d['X'])),
           'n_cheat_sides': int(np.sum(d['y_game'])),
           'n_plies': int(len(y)), 'n_injected': int(y.sum()),
           'n_players': int(len(accounts)),
           'n_players_also_in_2017_corpus': int(len(accounts & old)),
           'n_banned_excluded_accounts': json.load(open(os.path.join(TD, 'banned.json')))['n_flagged'],
           'auc': {}, 'delta': {}, 'tpr_at_val_fixed_1pct': {}}
    for st in STACKS:
        s = frames[st]['score']
        f = lambda ix, s=s: auc_of(y[ix], s[ix])
        v, info = C.bootstrap(f, clus, reps=2000, seed=1)
        res['auc'][st] = C.summarise(f(np.arange(len(y))), v, info, st, null=0.5)
        res['tpr_at_val_fixed_1pct'][st] = rates(y, s, q1['val_fixed']['1pct'][st]['threshold'])
    for st in ('sf+maia2', 'sf+maia3'):
        sa, sb = frames[st]['score'], frames['sf']['score']
        v, info = C.paired_delta(lambda ix: auc_of(y[ix], sa[ix]),
                                 lambda ix: auc_of(y[ix], sb[ix]), clus,
                                 reps=2000, seed=2)
        res['delta'][st] = C.summarise(auc_of(y, sa) - auc_of(y, sb), v, info,
                                       f'{st} - sf ({MONTH})')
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
    json.dump(res, open(os.path.join(OD, 'R2_temporal.json'), 'w'), indent=2, default=float)
    print(json.dumps({k: res[k] for k in ('n_games', 'n_sides', 'n_plies', 'n_injected',
                                          'n_players', 'n_players_also_in_2017_corpus')}))


if __name__ == '__main__':
    os.makedirs(TD, exist_ok=True)
    stage_data()
    stage_extract()
    stage_eval()
    log('temporal done')
