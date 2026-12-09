#!/usr/bin/env python3
"""
record_provenance.py — pin down exactly what produced the v2 feature files.

Every number in the paper traces back to one extraction run, and that run
depends on four separately-versioned model families (Stockfish, lc0 + the
Maia-1 weight ladder, Maia-2, Maia-3) plus a probe grid. Recording the versions
and checksums after the fact is what makes the extraction reproducible, and it
is also the only way to catch a shard that was silently extracted against a
different model than its neighbours.

Writes study_data/PROVENANCE_v2.json and a readable PROVENANCE_v2.md.
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'study_data')

SHARDS = """gen_1100_inj gen_1300_inj gen_1500_inj gen_1700_inj gen_1900_inj
gen2_1100_1300_inj gen2_1400_1600_inj gen2_1700_1900_inj
real_1100_1300_inj real_1400_1600_inj real_1700_1900_inj real_2000_2200_inj
real_2300_2500_inj real_2300_2500b_inj real_2500_3000_inj
hybrid_1100 hybrid_1300 hybrid_1500 hybrid_1700 hybrid_1900
validation_banned""".split()


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def engine_id(exe, args=()):
    """First `id name` line an UCI engine reports."""
    try:
        p = subprocess.run([exe] + list(args), input='uci\nquit\n',
                           capture_output=True, text=True, timeout=60)
        for line in (p.stdout or '').splitlines():
            if line.startswith('id name'):
                return line[len('id name'):].strip()
        return (p.stdout or p.stderr or '').strip().splitlines()[:1]
    except Exception as e:
        return f'<unavailable: {e}>'


def pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def maia3_provenance(model):
    """Model spec, HF snapshot revision and checkpoint checksum."""
    info = {'model': model}
    try:
        import maia3.uci as U
        cfg = U.parse_args(['--model', model])
        spec = getattr(cfg, 'model_spec', None)
        if spec is not None:
            info.update({'repo_id': getattr(spec, 'repo_id', None),
                         'checkpoint_filename':
                             getattr(spec, 'checkpoint_filename', None),
                         'architecture': dict(getattr(spec, 'config', {}) or {})})
        info['device'] = getattr(cfg, 'device', None)
        info['use_amp'] = getattr(cfg, 'use_amp', None)
    except Exception as e:
        info['error'] = str(e)

    hub = os.path.join(os.path.expanduser('~'), '.cache', 'huggingface', 'hub')
    repo = (info.get('repo_id') or '').replace('/', '--')
    root = os.path.join(hub, f'models--{repo}', 'snapshots')
    if repo and os.path.isdir(root):
        revs = sorted(os.listdir(root))
        info['hf_snapshot_revisions'] = revs
        for rev in revs:
            ck = os.path.join(root, rev, info.get('checkpoint_filename') or '')
            if os.path.isfile(ck):
                info['resolved_revision'] = rev
                info['checkpoint_path'] = ck
                info['checkpoint_sha256'] = sha256(ck)
                info['checkpoint_bytes'] = os.path.getsize(ck)
                break
    return info


def const_from_extractor(name):
    """Read a module-level constant without importing torch/lc0 machinery."""
    src = open(os.path.join(HERE, 'extract_features.py'), encoding='utf-8').read()
    m = re.search(rf'^{name}\s*=\s*(.+)$', src, re.M)
    if not m:
        return None
    try:
        return json.loads(m.group(1).replace("'", '"'))
    except Exception:
        return m.group(1).strip()


def shard_stats(base, suffix):
    fp = os.path.join(OUT, f'{base}{suffix}_features.jsonl')
    lp = os.path.join(OUT, f'{base}_labels.jsonl')
    st = {'shard': base, 'labels': 0, 'games': 0, 'moves': 0,
          'cheat_games': 0, 'schemas': [], 'complete': False}
    if os.path.isfile(lp):
        st['labels'] = sum(1 for _ in open(lp, encoding='utf-8'))
    if not os.path.isfile(fp):
        st['status'] = 'MISSING'
        return st

    schemas, moves, cheat, n = set(), 0, 0, 0
    for line in open(fp, encoding='utf-8'):
        try:
            r = json.loads(line)
        except Exception:
            st['status'] = 'CORRUPT_LINE'
            continue
        n += 1
        schemas.add(r.get('schema', '<none>'))
        moves += int(r.get('n_moves') or r.get('moves_count') or 0)
        if r.get('phase') == 'cheat':
            cheat += 1
    st.update({'games': n, 'moves': moves, 'cheat_games': cheat,
               'schemas': sorted(schemas),
               'complete': n >= st['labels'] > 0,
               'mtime': dt.datetime.fromtimestamp(
                   os.path.getmtime(fp)).isoformat(timespec='seconds')})
    st['status'] = 'OK' if st['complete'] else 'INCOMPLETE'
    for marker, key in (('_v2.skip', 'skipped'), ('_v2.fails', 'retries'),
                        ('_v2.lock', 'lock_present')):
        p = os.path.join(OUT, base + marker)
        if os.path.exists(p):
            st[key] = open(p, encoding='utf-8').read().strip() or True
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--suffix', default='_v2')
    ap.add_argument('--stockfish', default=os.path.join(HERE, '..', 'stockfish',
                                                        'stockfish.exe'))
    ap.add_argument('--lc0', default=os.path.join(HERE, '..', 'Lc0', 'lc0.exe'))
    ap.add_argument('--maia-dir', default=os.path.join(HERE, '..', 'maia_weights'))
    ap.add_argument('--maia3-model', default='maia3-5m')
    args = ap.parse_args()

    prov = {
        'recorded_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'feature_schema': const_from_extractor('FEATURE_SCHEMA'),
        'output_suffix': args.suffix,
        'host': {
            'platform': platform.platform(),
            'processor': platform.processor(),
            'python': sys.version.split()[0],
        },
        'stockfish': {
            'id': engine_id(args.stockfish),
            'sha256': sha256(args.stockfish) if os.path.isfile(args.stockfish) else None,
            'depths': const_from_extractor('SF_DEPTHS'),
            'multipv': const_from_extractor('MULTIPV'),
            'threads_per_worker': 2,
        },
        'lc0_maia1': {
            'id': engine_id(args.lc0),
            'weights': {},
            'note': 'policy read at nodes=1 (policy head), never under MCTS',
        },
        'maia2': {
            'probes': const_from_extractor('MAIA2_PROBES'),
            'model_type': 'rapid',
            'package_version': pkg_version('maia2'),
            'note': 'rating conditioning saturates at/above 2000',
        },
        'maia3': dict(maia3_provenance(args.maia3_model),
                      probes=const_from_extractor('MAIA3_PROBES'),
                      package_version=pkg_version('maia3'),
                      torch_version=pkg_version('torch'),
                      torch_threads=int(os.environ.get('SELIERI_TORCH_THREADS', '1')),
                      note='policy-only batched forward; probes batched along dim 0'),
        'wdl_rescale': {
            'wdl_max_s': const_from_extractor('WDL_MAX_S'),
            'min_draw_prob': const_from_extractor('MIN_DRAW_PROB'),
        },
    }

    if os.path.isdir(args.maia_dir):
        for w in sorted(os.listdir(args.maia_dir)):
            p = os.path.join(args.maia_dir, w)
            if os.path.isfile(p):
                prov['lc0_maia1']['weights'][w] = sha256(p)

    shards = [shard_stats(b, args.suffix) for b in SHARDS]
    prov['shards'] = shards
    prov['totals'] = {
        'shards': len(shards),
        'shards_complete': sum(1 for s in shards if s['status'] == 'OK'),
        'games': sum(s['games'] for s in shards),
        'labels': sum(s['labels'] for s in shards),
        'moves': sum(s['moves'] for s in shards),
        'cheat_games': sum(s['cheat_games'] for s in shards),
    }
    seen = sorted({x for s in shards for x in s['schemas']})
    prov['totals']['distinct_schemas_seen'] = seen
    prov['totals']['schema_consistent'] = len(seen) <= 1

    jp = os.path.join(OUT, f'PROVENANCE{args.suffix}.json')
    with open(jp, 'w', encoding='utf-8') as f:
        json.dump(prov, f, indent=2)

    md = [f'# Extraction provenance — schema `{prov["feature_schema"]}`', '',
          f'Recorded {prov["recorded_utc"]} on {prov["host"]["platform"]}, '
          f'Python {prov["host"]["python"]}.', '',
          '## Models', '',
          f'| channel | version | conditioning |', '|---|---|---|',
          f'| Stockfish | {prov["stockfish"]["id"]} | depths '
          f'{prov["stockfish"]["depths"]}, MultiPV {prov["stockfish"]["multipv"]} |',
          f'| lc0 / Maia-1 | {prov["lc0_maia1"]["id"]} | '
          f'{len(prov["lc0_maia1"]["weights"])} weight files, nodes=1 |',
          f'| Maia-2 | {prov["maia2"]["package_version"]} | '
          f'probes {prov["maia2"]["probes"]} |',
          f'| Maia-3 | {prov["maia3"].get("model")} @ '
          f'{str(prov["maia3"].get("resolved_revision"))[:12]} | '
          f'probes {prov["maia3"].get("probes")} |', '',
          f'Maia-3 checkpoint `{prov["maia3"].get("checkpoint_filename")}` '
          f'sha256 `{prov["maia3"].get("checkpoint_sha256")}`.', '',
          '## Shards', '',
          '| shard | labels | games | moves | status |', '|---|---|---|---|---|']
    for s in shards:
        md.append(f'| {s["shard"]} | {s["labels"]} | {s["games"]} | '
                  f'{s["moves"]} | {s["status"]} |')
    t = prov['totals']
    md += ['', f'**Total: {t["games"]} games / {t["moves"]} moves across '
               f'{t["shards_complete"]}/{t["shards"]} complete shards.** '
               f'Schema consistent: {t["schema_consistent"]} '
               f'({", ".join(t["distinct_schemas_seen"]) or "none"}).', '']
    mp = os.path.join(OUT, f'PROVENANCE{args.suffix}.md')
    with open(mp, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))

    print('\n'.join(md[-len(shards) - 8:]))
    print(f'\nwrote {jp}\nwrote {mp}')


if __name__ == '__main__':
    main()
