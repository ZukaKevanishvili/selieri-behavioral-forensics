#!/usr/bin/env python3
"""
extract_guard.py — keep concurrent feature extraction inside available RAM.

Each extraction worker holds ~2.2 GB (Stockfish, nine lc0 processes, two torch
checkpoints). The injection-sensitivity build launches nine at once, which
needs ~19.5 GB — more than is free while the analysis jobs are also running,
and paging would make the extraction slower than running fewer workers.

Retires the newest workers down to a cap. Killing one is safe and cheap:
extraction is `--resume` per shard and each worker writes its own output file,
so a retired shard picks up from the rows already written when relaunched.
"""

import argparse
import time

import psutil


def workers():
    out = []
    for p in psutil.process_iter(['name', 'create_time']):
        try:
            if p.info['name'] != 'python.exe':
                continue
            if 'extract_features.py' in ' '.join(p.cmdline()):
                out.append(p)
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--max-workers', type=int, default=6)
    ap.add_argument('--min-free-gb', type=float, default=3.0)
    ap.add_argument('--watch-seconds', type=float, default=0,
                    help='0 = act once and exit')
    ap.add_argument('--interval', type=float, default=60)
    args = ap.parse_args()

    deadline = time.time() + args.watch_seconds
    while True:
        ws = workers()
        vm = psutil.virtual_memory()
        free = vm.available / 2 ** 30
        over = len(ws) - args.max_workers
        if over > 0 or free < args.min_free_gb:
            need = max(over, 0)
            if free < args.min_free_gb:
                need = max(need, 1)
            ws.sort(key=lambda p: p.create_time(), reverse=True)
            killed = 0
            for p in ws[:need]:
                try:
                    for ch in p.children(recursive=True):
                        try:
                            ch.kill()
                        except psutil.NoSuchProcess:
                            pass
                    p.kill()
                    killed += 1
                except psutil.NoSuchProcess:
                    pass
            print('%d workers, %.1f GB free -> retired %d (resumable)'
                  % (len(ws), free, killed), flush=True)
        else:
            print('%d workers, %.1f GB free - ok' % (len(ws), free), flush=True)
        if time.time() >= deadline:
            break
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
