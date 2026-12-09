#!/usr/bin/env python3
"""
bench_workers.py — pick the worker count with the best stable total throughput.

Assuming "more workers is better" would be a guess, and an expensive one: each
worker runs Stockfish (2 threads), nine lc0 processes, a Maia-2 torch model and
a Maia-3 torch model on a 16-thread machine, so oversubscription is a live risk.
The Maia-3 channel already showed how sharp that penalty is — 5 s/game in
isolation, 200+ s/game once it was competing for cores.

Each config gets N disjoint sub-shards (so workers never contend for a lock) and
runs the real extractor. The first game per worker absorbs model loading (nine
lc0 processes, two torch checkpoints); throughput is reported from the games
after it, which is what a 200-game shard actually sees.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

import chess.pgn
import psutil

# matches e.g.   g12 clean plies= 78  [3 done, 611s, 203.7s/game]
PROG_RE = re.compile(r'\[(\d+) done, ([\d.]+)s,')


def make_subshards(pgn, labels, out_dir, n_workers, per_worker, tag):
    """Disjoint slices of a real shard, one per worker.

    A label row's game_id indexes into the shard's PGN, and the two are NOT
    positionally aligned: split_banned.py drops label rows for later-banned
    accounts while leaving their games in the PGN, so real_1400_1600 carries
    186 labels against 200 games. Pairing by list position instead of game_id
    mismatches nearly every game, which the extractor rejects as a ply mismatch.
    """
    rows = [json.loads(l) for l in open(labels, encoding='utf-8')]
    games = []
    with open(pgn, encoding='utf-8') as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            games.append(g)
    rows = [r for r in rows if 0 <= r.get('game_id', -1) < len(games)]

    made, k = [], 0
    for w in range(n_workers):
        gp = os.path.join(out_dir, f'bench_{tag}_w{w}_games.pgn')
        lp = os.path.join(out_dir, f'bench_{tag}_w{w}_labels.jsonl')
        with open(gp, 'w', encoding='utf-8') as fp, \
             open(lp, 'w', encoding='utf-8') as fl:
            for j in range(per_worker):
                if k >= len(rows):
                    break
                r = dict(rows[k])
                print(games[r['game_id']], file=fp, end='\n\n')
                r['game_id'] = j
                fl.write(json.dumps(r) + '\n')
                k += 1
        made.append((gp, lp))
    return made


class Sampler(threading.Thread):
    """CPU% and RSS of the extraction tree, sampled while the config runs."""

    NAMES = ('python.exe', 'lc0.exe', 'stockfish.exe',
             'python', 'lc0', 'stockfish')

    def __init__(self, interval=5.0):
        super().__init__(daemon=True)
        self.interval, self.stop_flag = interval, False
        self.cpu, self.ram, self.procs = [], [], []

    def run(self):
        while not self.stop_flag:
            self.cpu.append(psutil.cpu_percent(interval=self.interval))
            rss, n = 0, 0
            for p in psutil.process_iter(['name', 'memory_info']):
                try:
                    if p.info['name'] in self.NAMES:
                        rss += p.info['memory_info'].rss
                        n += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            self.ram.append(rss / 2 ** 20)
            self.procs.append(n)


def parse_worker_log(path):
    """-> (games, steady-state seconds per game or None).

    Cumulative elapsed is printed per game, so subtracting the first game's
    figure strips model-loading cost out of the rate.
    """
    pts = []
    if os.path.exists(path):
        for line in open(path, encoding='utf-8', errors='replace'):
            m = PROG_RE.search(line)
            if m:
                pts.append((int(m.group(1)), float(m.group(2))))
    if len(pts) < 2:
        return (pts[0][0] if pts else 0), None
    (n0, t0), (n1, t1) = pts[0], pts[-1]
    return n1, ((t1 - t0) / (n1 - n0) if n1 > n0 else None)


def run_config(n_workers, per_worker, pgn, labels, out_dir, script_dir):
    tag = f'{n_workers}w'
    shards = make_subshards(pgn, labels, out_dir, n_workers, per_worker, tag)
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                'SELIERI_TORCH_THREADS': '1', 'PYTHONIOENCODING': 'utf-8'})

    procs, logs, logpaths = [], [], []
    sampler = Sampler()
    sampler.start()
    t_start = time.time()
    for w, (gp, lp) in enumerate(shards):
        outp = os.path.join(out_dir, f'bench_{tag}_w{w}_features.jsonl')
        if os.path.exists(outp):
            os.remove(outp)
        lpth = os.path.join(out_dir, f'bench_{tag}_w{w}.log')
        logpaths.append(lpth)
        log = open(lpth, 'w', encoding='utf-8')
        logs.append(log)
        procs.append(subprocess.Popen(
            [sys.executable, '-u',
             os.path.join(script_dir, 'extract_features.py'),
             '--pgn', gp, '--labels', lp, '--out', outp, '--threads', '2'],
            stdout=log, stderr=subprocess.STDOUT, env=env, cwd=script_dir))

    rcs = [p.wait() for p in procs]
    wall = time.time() - t_start
    sampler.stop_flag = True
    sampler.join(timeout=15)
    for l in logs:
        l.close()

    # Steady-state rate per worker, then total machine throughput.
    rates, done = [], 0
    for lpth in logpaths:
        n, spg = parse_worker_log(lpth)
        done += n
        if spg:
            rates.append(spg)
    spg = sum(rates) / len(rates) if rates else None
    steady_gph = (3600.0 / spg * n_workers) if spg else 0.0

    incomplete = 0
    for w in range(n_workers):
        outp = os.path.join(out_dir, f'bench_{tag}_w{w}_features.jsonl')
        n = sum(1 for _ in open(outp, encoding='utf-8')) \
            if os.path.exists(outp) else 0
        if n < per_worker:
            incomplete += 1

    return {
        'workers': n_workers, 'per_worker': per_worker,
        'wall_seconds': wall, 'games': done,
        'nonzero_exit': sum(1 for r in rcs if r != 0),
        'incomplete_workers': incomplete,
        'naive_gph': done / wall * 3600 if wall else 0.0,
        'steady_s_per_game': spg, 'steady_gph': steady_gph,
        'steady_per_worker_gph': steady_gph / n_workers if n_workers else 0.0,
        'cpu_mean': sum(sampler.cpu) / len(sampler.cpu) if sampler.cpu else None,
        'cpu_max': max(sampler.cpu) if sampler.cpu else None,
        'ram_peak_mb': max(sampler.ram) if sampler.ram else None,
        'procs_peak': max(sampler.procs) if sampler.procs else None,
    }


def wait_until_quiet(max_pct, need, sample_s, max_hours):
    """Block until the machine is actually free, or give up.

    A throughput benchmark run against a busy machine measures the other
    workload, not the extractor: the first attempt here started while League of
    Legends and eight cpptools-srv2 IntelliSense workers were holding the CPU at
    94%, which would have made every worker count look equally bad and picked a
    configuration on noise.
    """
    deadline = time.time() + max_hours * 3600
    streak, last_report = 0, 0.0
    while time.time() < deadline:
        pct = psutil.cpu_percent(interval=sample_s)
        if pct <= max_pct:
            streak += 1
            print(f'  quiet {streak}/{need} ({pct:.0f}% CPU)', flush=True)
            if streak >= need:
                return True
        else:
            if streak or time.time() - last_report > 300:
                last_report = time.time()
                busy = []
                for p in psutil.process_iter(['name']):
                    try:
                        # "System Idle Process" accounts for UNUSED cores, so it
                        # reads highest exactly when the machine is quietest
                        if p.info['name'] in ('System Idle Process', 'Idle'):
                            continue
                        c = p.cpu_percent(None)
                        if c > 20:
                            busy.append((c, p.info['name']))
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                busy.sort(reverse=True)
                top = ', '.join(f'{n} {c:.0f}%' for c, n in busy[:4])
                print(f'  busy: {pct:.0f}% CPU  [{top}]  waiting...', flush=True)
            streak = 0
    print(f'  gave up waiting after {max_hours} h; machine never went quiet.')
    return False


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--wait-idle-pct', type=float, default=20.0,
                    help='benchmark only once total CPU sits at or below this')
    ap.add_argument('--wait-idle-samples', type=int, default=4)
    ap.add_argument('--wait-sample-seconds', type=float, default=30.0)
    ap.add_argument('--wait-max-hours', type=float, default=0.0,
                    help='0 disables the idle gate')
    ap.add_argument('--pgn', default='../study_data/real_1400_1600_inj_games.pgn')
    ap.add_argument('--labels',
                    default='../study_data/real_1400_1600_inj_labels.jsonl')
    ap.add_argument('--out-dir', default='../study_data/bench')
    ap.add_argument('--configs', nargs='+', type=int, default=[4, 6, 8])
    ap.add_argument('--per-worker', type=int, default=3)
    ap.add_argument('--total', type=int, default=3761,
                    help='corpus size, for the projected wall-clock estimate')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))

    def rel(p):
        return p if os.path.isabs(p) else os.path.join(here, p)

    out_dir = rel(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print(f'  machine: {psutil.cpu_count(logical=False)} physical / '
          f'{psutil.cpu_count()} logical cores, '
          f'{psutil.virtual_memory().total / 2 ** 30:.1f} GB RAM', flush=True)
    if args.wait_max_hours > 0:
        print(f'  waiting for CPU <= {args.wait_idle_pct:.0f}% '
              f'({args.wait_idle_samples} consecutive '
              f'{args.wait_sample_seconds:.0f}s samples)', flush=True)
        if not wait_until_quiet(args.wait_idle_pct, args.wait_idle_samples,
                                args.wait_sample_seconds, args.wait_max_hours):
            return 2
    idle = psutil.cpu_percent(interval=3.0)
    print(f'  idle CPU before benchmark: {idle:.1f}%')
    print(f'  configs {args.configs}, {args.per_worker} games/worker '
          f'(first game absorbs model load)\n')

    rows = []
    for n in args.configs:
        print(f'  --- {n} workers ...', flush=True)
        r = run_config(n, args.per_worker, rel(args.pgn), rel(args.labels),
                       out_dir, here)
        rows.append(r)
        spg = r['steady_s_per_game']
        rate = f'{spg:.1f}s/game/worker -> {r["steady_gph"]:.1f} games/h' \
            if spg else 'NO STEADY-STATE SAMPLES (workers produced <2 games)'
        print(f'      {r["games"]} games, wall {r["wall_seconds"]:.0f}s | '
              f'steady {rate} | '
              f'CPU {r["cpu_mean"]:.0f}% (max {r["cpu_max"]:.0f}%) | '
              f'RAM {r["ram_peak_mb"]:.0f} MB / {r["procs_peak"]} procs | '
              f'exit!=0: {r["nonzero_exit"]}, incomplete: '
              f'{r["incomplete_workers"]}', flush=True)
        with open(os.path.join(out_dir, 'bench_results.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(rows, f, indent=2)

    print()
    hdr = (f'  {"workers":>7s} {"s/game/wk":>10s} {"games/h":>8s} '
           f'{"per-wk g/h":>11s} {"CPU%":>6s} {"RAM MB":>8s} {"procs":>6s} '
           f'{"bad":>4s}')
    print(hdr)
    print('  ' + '-' * (len(hdr) - 2))
    for r in rows:
        if not r['steady_s_per_game']:
            print(f'  {r["workers"]:>7d} {"n/a":>10s}')
            continue
        print(f'  {r["workers"]:>7d} {r["steady_s_per_game"]:>10.1f} '
              f'{r["steady_gph"]:>8.1f} {r["steady_per_worker_gph"]:>11.2f} '
              f'{r["cpu_mean"]:>6.0f} {r["ram_peak_mb"]:>8.0f} '
              f'{r["procs_peak"]:>6d} '
              f'{r["nonzero_exit"] + r["incomplete_workers"]:>4d}')

    ok = [r for r in rows
          if r['nonzero_exit'] == 0 and r['incomplete_workers'] == 0]
    best = max(ok or rows, key=lambda r: r['steady_gph'])
    print()
    print(f'  BEST STABLE: {best["workers"]} workers, '
          f'{best["steady_gph"]:.1f} games/h')
    print(f'  -> {args.total} games in '
          f'{args.total / max(best["steady_gph"], 1e-9):.1f} h')
    if len(rows) > 1:
        base = rows[0]
        print('  scaling vs %dw: ' % base['workers'] + ', '.join(
            f'{r["workers"]}w x'
            f'{r["steady_gph"] / max(base["steady_gph"], 1e-9):.2f}'
            for r in rows))


if __name__ == '__main__':
    raise SystemExit(main())
