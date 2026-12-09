#!/usr/bin/env python3
"""Wait for inject_leela.py, shard, extract (no Maia-1; the scored stacks do
not use it) at below-normal priority, then run review2_leela_eval.py."""
import json
import os
import subprocess
import sys
import time

import chess.pgn

HERE = os.path.dirname(os.path.abspath(__file__))
OD = os.path.join(HERE, '..', 'study_data', 'review2')
FD = os.path.join(OD, 'leela_feat')
NSH = 6
BELOW = 0x00004000


def nlines(p):
    return sum(1 for _ in open(p, encoding='utf-8')) if os.path.isfile(p) else 0


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def main():
    want = {0: 139, 1: 139}
    while any(nlines(os.path.join(OD, f'leela_p{k}_labels.jsonl')) < n
              for k, n in want.items()):
        time.sleep(60)
    time.sleep(20)
    log('injection complete')
    os.makedirs(FD, exist_ok=True)
    rows, games = [], []
    for k in (0, 1):
        lab = [json.loads(l) for l in open(os.path.join(OD, f'leela_p{k}_labels.jsonl'), encoding='utf-8')]
        gs = []
        with open(os.path.join(OD, f'leela_p{k}_games.pgn'), encoding='utf-8') as f:
            while True:
                g = chess.pgn.read_game(f)
                if g is None:
                    break
                gs.append(g)
        assert len(gs) == len(lab), (k, len(gs), len(lab))
        for r, g in zip(lab, gs):
            assert g.headers.get('Site') == r['site']
            rows.append(r)
            games.append(g)
    log('games', len(rows), 'cheat', sum(r['phase'] == 'cheat' for r in rows),
        'injected', sum(r['cheat_moves_white'] + r['cheat_moves_black'] for r in rows))
    procs = []
    for k in range(NSH):
        part = list(range(k, len(rows), NSH))
        pre = os.path.join(FD, f'leela_p{k}')
        if nlines(pre + '_v2_features.jsonl') >= len(part):
            continue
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
            stdout=open(pre + '_extract.log', 'w'), stderr=subprocess.STDOUT))
        log('launched shard', k, len(part), 'games')
    for p in procs:
        p.wait()
    log('extraction done')
    while not os.path.isfile(os.path.join(OD, 'R2_Q1_RESULTS.json')):
        time.sleep(60)
    subprocess.run([sys.executable, 'review2_leela_eval.py'], cwd=HERE,
                   creationflags=BELOW,
                   stdout=open(os.path.join(OD, 'leela_eval.log'), 'w'),
                   stderr=subprocess.STDOUT)
    log('leela eval done')


if __name__ == '__main__':
    main()
