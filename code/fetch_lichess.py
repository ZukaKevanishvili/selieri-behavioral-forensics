#!/usr/bin/env python3
"""
fetch_lichess.py — rating-stratified sampling of real human games from the
Lichess open database (CC0).

The pilot dataset was Maia-vs-Maia: the same network that generated the "clean"
moves was also used to score human-likeness, which makes any measured
human-likeness benefit partly self-fulfilling. It also carried no rating
information at all (WhiteElo was '?' for all 2,000 games), so the claim this
study is built on — that a human-likeness channel suppresses false positives on
*strong legitimate players* — could not be tested even in principle.

This script replaces the clean class with genuine human games, sampled inside a
specified rating band.

The monthly dumps are large (a 2017 month is ~3.5 GB compressed, recent months
are far bigger), but they are streamed and decompressed incrementally and the
scan aborts as soon as the target sample size is reached, so only the prefix of
the file that is actually consumed gets downloaded. A 2200+ band typically
yields ~0.5-1% of scanned games, so a 1,000-game sample reads on the order of
100-200 MB rather than the whole archive.

Usage
-----
  python fetch_lichess.py --month 2017-04 --elo-min 2200 --elo-max 2600 \
                          --n 1000 --out ../study_data/clean_2200_2600.pgn

  # list what months exist
  python fetch_lichess.py --list-months
"""

import argparse
import io
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

import requests
import zstandard

DB_BASE = 'https://database.lichess.org/standard'
LIST_URL = f'{DB_BASE}/list.txt'

# Lichess time-control classes by initial seconds + 40*increment.
# Cheating with engine assistance needs time to consult, so the default keeps
# rapid and classical and drops bullet/blitz.
TIME_CLASSES = {
    'ultrabullet': (0, 29),
    'bullet':      (29, 179),
    'blitz':       (179, 479),
    'rapid':       (479, 1499),
    'classical':   (1499, 10 ** 9),
}

HDR_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"(.*)"\]\s*$')
CLK_RE = re.compile(r'\[%clk\s')
TC_RE = re.compile(r'^(\d+)\+(\d+)$')


def _count_pgn_games(path):
    """Number of complete games already written to a PGN."""
    if not os.path.isfile(path):
        return 0
    n = 0
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith('[Event '):
                n += 1
    return n


def _count_lines(path):
    if not os.path.isfile(path):
        return 0
    with open(path, encoding='utf-8', errors='replace') as f:
        return sum(1 for _ in f)


def _trim_pgn(path, keep):
    """Truncate a PGN to its first `keep` games.

    The sidecar record is written after the PGN entry, so an interrupted run can
    leave the PGN one game ahead of the sidecar. Trimming keeps the two exactly
    in step, which is what makes appending safe.
    """
    if not os.path.isfile(path) or keep < 0:
        return
    out, n = [], 0
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith('[Event '):
                n += 1
                if n > keep:
                    break
            out.append(line)
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(out)


def list_months():
    r = requests.get(LIST_URL, timeout=60)
    r.raise_for_status()
    months = []
    for line in r.text.splitlines():
        line = line.strip()
        if line.endswith('.pgn.zst'):
            m = re.search(r'(\d{4}-\d{2})\.pgn\.zst$', line)
            if m:
                months.append(m.group(1))
    return sorted(months)


def time_class_of(tc: str):
    """Map a PGN TimeControl header to a Lichess speed class."""
    m = TC_RE.match(tc or '')
    if not m:
        return None
    base, inc = int(m.group(1)), int(m.group(2))
    total = base + 40 * inc
    for name, (lo, hi) in TIME_CLASSES.items():
        if lo <= total < hi:
            return name
    return None


def iter_games(month, timeout=120, chunk_mb=8):
    """Stream the monthly dump and yield (headers dict, movetext str)."""
    url = f'{DB_BASE}/lichess_db_standard_rated_{month}.pgn.zst'
    resp = requests.get(url, stream=True, timeout=timeout)
    resp.raise_for_status()
    total = int(resp.headers.get('Content-Length', 0))
    print(f'  source: {url}')
    print(f'  size:   {total/1e9:.2f} GB compressed (streamed, aborted early)')

    dctx = zstandard.ZstdDecompressor(max_window_size=2 ** 31)
    reader = dctx.stream_reader(resp.raw, read_size=chunk_mb * 1024 * 1024)
    text = io.TextIOWrapper(reader, encoding='utf-8', errors='replace',
                            newline='\n')

    headers, movelines, in_moves = {}, [], False
    for line in text:
        line = line.rstrip('\n')
        if line.startswith('['):
            if in_moves:
                yield headers, ' '.join(movelines).strip()
                headers, movelines, in_moves = {}, [], False
            m = HDR_RE.match(line)
            if m:
                headers[m.group(1)] = m.group(2)
        elif line.strip() == '':
            if in_moves and movelines:
                yield headers, ' '.join(movelines).strip()
                headers, movelines, in_moves = {}, [], False
        else:
            in_moves = True
            movelines.append(line.strip())
    if headers and movelines:
        yield headers, ' '.join(movelines).strip()


def ply_count(movetext):
    """Cheap ply count: number of SAN tokens outside comments/variations."""
    txt = re.sub(r'\{[^}]*\}', ' ', movetext)
    txt = re.sub(r'\d+\.(\.\.)?', ' ', txt)
    txt = re.sub(r'[?!]+', ' ', txt)
    toks = [t for t in txt.split()
            if t not in ('1-0', '0-1', '1/2-1/2', '*') and not t.startswith('$')]
    return len(toks)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list-months', action='store_true')
    ap.add_argument('--month', default='2017-04',
                    help='YYYY-MM of the monthly dump (default 2017-04; %%clk '
                         'annotations are reliably present from 2017 onward)')
    ap.add_argument('--elo-min', type=int, default=2200)
    ap.add_argument('--elo-max', type=int, default=2600)
    ap.add_argument('--n', type=int, default=1000, help='games to collect')
    ap.add_argument('--out', required=False, default='clean_games.pgn')
    ap.add_argument('--time-classes', default='rapid,classical',
                    help='comma list from ultrabullet,bullet,blitz,rapid,classical')
    ap.add_argument('--min-plies', type=int, default=40)
    ap.add_argument('--max-plies', type=int, default=110,
                    help='~55 moves; keeps real and synthetic length distributions aligned')
    ap.add_argument('--max-per-player', type=int, default=5,
                    help='cap games per player so no account dominates the band')
    ap.add_argument('--require-clock', action='store_true', default=True)
    ap.add_argument('--no-require-clock', dest='require_clock', action='store_false')
    ap.add_argument('--max-scan', type=int, default=5_000_000,
                    help='give up after scanning this many games')
    args = ap.parse_args()

    if args.list_months:
        for m in list_months():
            print(m)
        return

    want_classes = {c.strip() for c in args.time_classes.split(',') if c.strip()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    # Resume: keep whatever was already collected and top up to --n. Games are
    # identified by their Lichess Site URL so a re-scan cannot duplicate them.
    meta_path_pre = os.path.splitext(args.out)[0] + '_meta.jsonl'
    done_n = _count_lines(meta_path_pre)
    seen_sites = set()
    if done_n:
        _trim_pgn(args.out, done_n)
        with open(meta_path_pre, encoding='utf-8', errors='replace') as f:
            for line in f:
                try:
                    seen_sites.add(json.loads(line).get('site', ''))
                except Exception:
                    pass
        print(f'  resuming: {done_n} games already collected')
    out_mode = 'a' if done_n else 'w'

    kept = done_n
    scanned = 0
    per_player = Counter()
    reject = defaultdict(int)
    elos = []
    t0 = time.time()

    meta_path = os.path.splitext(args.out)[0] + '_meta.jsonl'
    print(f'\n[fetch_lichess] month={args.month} band={args.elo_min}-{args.elo_max} '
          f'target={args.n} classes={sorted(want_classes)}')

    with open(args.out, out_mode, encoding='utf-8') as fout, \
         open(meta_path, out_mode, encoding='utf-8') as fmeta:
        for headers, movetext in iter_games(args.month):
            scanned += 1
            if scanned % 200_000 == 0:
                print(f'    scanned {scanned:,}  kept {kept}  '
                      f'[{time.time()-t0:.0f}s]')

            if scanned > args.max_scan:
                print('    hit --max-scan limit')
                break

            we, be = headers.get('WhiteElo', '?'), headers.get('BlackElo', '?')
            if not (we.isdigit() and be.isdigit()):
                reject['no_elo'] += 1
                continue
            we, be = int(we), int(be)
            if not (args.elo_min <= we <= args.elo_max and
                    args.elo_min <= be <= args.elo_max):
                reject['elo_band'] += 1
                continue

            tclass = time_class_of(headers.get('TimeControl', ''))
            if tclass not in want_classes:
                reject['time_class'] += 1
                continue

            if headers.get('Termination', 'Normal') not in ('Normal', 'Time forfeit'):
                reject['termination'] += 1
                continue

            if args.require_clock and not CLK_RE.search(movetext):
                reject['no_clock'] += 1
                continue

            n_ply = ply_count(movetext)
            if not (args.min_plies <= n_ply <= args.max_plies):
                reject['ply_count'] += 1
                continue

            if headers.get('Site', '') in seen_sites:
                reject['already_have'] += 1
                continue

            w, b = headers.get('White', '?'), headers.get('Black', '?')
            if (per_player[w] >= args.max_per_player or
                    per_player[b] >= args.max_per_player):
                reject['player_cap'] += 1
                continue

            per_player[w] += 1
            per_player[b] += 1
            elos.extend([we, be])

            for k, v in headers.items():
                fout.write(f'[{k} "{v}"]\n')
            fout.write('\n' + movetext + '\n\n')
            fmeta.write(json.dumps({
                'game_id': kept, 'site': headers.get('Site', ''),
                'white': w, 'black': b, 'white_elo': we, 'black_elo': be,
                'time_control': headers.get('TimeControl', ''),
                'time_class': tclass, 'result': headers.get('Result', ''),
                'termination': headers.get('Termination', ''),
                'plies': n_ply, 'eco': headers.get('ECO', ''),
            }) + '\n')

            fout.flush()
            fmeta.flush()
            kept += 1
            if kept >= args.n:
                break

    dt = time.time() - t0
    print(f'\n  collected {kept} games from {scanned:,} scanned in {dt:.0f}s')
    if elos:
        elos.sort()
        print(f'  Elo: min={elos[0]} median={elos[len(elos)//2]} max={elos[-1]} '
              f'mean={sum(elos)/len(elos):.0f}')
    print(f'  yield rate: {kept/max(scanned,1):.3%}')
    print('  rejections:')
    for k, v in sorted(reject.items(), key=lambda x: -x[1]):
        print(f'    {k:14s} {v:,}')
    print(f'\n  PGN : {args.out}')
    print(f'  meta: {meta_path}')
    if kept < args.n:
        print(f'\n  WARNING: only {kept}/{args.n} collected — widen the band, '
              f'add time classes, or raise --max-scan.')


if __name__ == '__main__':
    main()
