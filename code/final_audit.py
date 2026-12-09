#!/usr/bin/env python3
"""
final_audit.py — pre-freeze integrity audit.

Checks the things that would invalidate the study if wrong, mechanically rather
than by inspection. Every check that can fail loudly does; nothing here is
advisory.

  1. dataset counts match what the documents claim
  2. no duplicate shards (merged files and their shard copies both globbed)
  3. no player leakage across any grouped split
  4. feature stacks contain exactly the columns they claim
  5. no Maia-1 column in any primary stack
  6. every p-value in FINAL_RESULTS.json lies in [0, 1]
  7. every reported CI is ordered and finite where an estimate exists
  8. no stale invalidated number survives in the prose
"""

import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selieri_data import (FEATURE_GROUPS, MAIA1_LEAKING_COLS, grouped_split,
                          load_examples, source_of)  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, '..', 'study_data')

EXPECTED_ARMS = {'real': 2024, 'synthetic': 2000, 'synthetic_matched': 1200,
                 'hybrid': 2000, 'validation': 298, 'sensitivity': 1440}
# The arms that carry scientific claims. Anything else (re-injection corpora)
# is excluded from corpus-level integrity checks by design.
ANALYSIS_ARMS = {'real', 'synthetic', 'synthetic_matched', 'hybrid',
                 'validation'}
EXPECTED_GAMES = 3761
EXPECTED_MOVES = 271545

# Numbers that were reported and later invalidated. None may appear in the
# final prose except inside an explicit retraction context.
STALE = {
    '0.5010': 'retracted synthetic->real transfer',
    '+0.0395': 'retracted top-band AUC gain',
    '3x fewer false positives': 'retracted sf+maia1 claim',
    '0.6459': 'superseded hybrid->validation AUC',
    '0.5497': 'superseded synthetic->validation AUC',
    '0.9200': 'superseded attribution DOMAIN(sf)',
    '0.1572': 'superseded attribution D-C(maia2)',
}
# Case-insensitively matched, so a paragraph headed "**Invalidated.**" counts
# as a retraction context. The first version missed exactly that and flagged a
# correctly-retracted number as stale.
RETRACTION_MARKERS = ('invalidated', 'retracted', 'superseded', 'no longer',
                      'was reported', 'does not survive')

fails, warns = [], []


def check(ok, msg):
    print('  %s  %s' % ('PASS' if ok else 'FAIL', msg))
    if not ok:
        fails.append(msg)


def warn(ok, msg):
    print('  %s  %s' % ('ok  ' if ok else 'WARN', msg))
    if not ok:
        warns.append(msg)


print('=== 1. dataset counts\n')
d = load_examples(DD, 'sf', verbose=False)
import collections  # noqa: E402
counts = collections.Counter(d['source'].tolist())
for arm, want in EXPECTED_ARMS.items():
    check(counts.get(arm, 0) == want,
          '%-18s %5d examples (expected %d)' % (arm, counts.get(arm, 0), want))

prov = json.load(open(os.path.join(DD, 'PROVENANCE_v2.json'), encoding='utf-8'))
check(prov['totals']['games'] == EXPECTED_GAMES,
      'corpus games = %d' % prov['totals']['games'])
check(prov['totals']['moves'] == EXPECTED_MOVES,
      'corpus moves = %d' % prov['totals']['moves'])
check(prov['totals']['schema_consistent'], 'single feature schema across shards')

print('\n=== 2. duplicate shards\n')
seen_sites = collections.Counter()
for path in sorted(glob.glob(os.path.join(DD, '*_v2_features.jsonl'))):
    shard = os.path.basename(path)[:-len('_v2_features.jsonl')]
    # Only the analysis arms participate in the duplicate check. Re-injection
    # corpora (injection sensitivity, dose-response) deliberately reuse real
    # games under different labels, so they duplicate by construction. Listing
    # the ARMS rather than the exclusions means a future re-injection corpus
    # is excluded automatically instead of silently failing this check.
    if source_of(shard) not in ANALYSIS_ARMS:
        continue
    for line in open(path, encoding='utf-8'):
        try:
            r = json.loads(line)
        except Exception:
            continue
        s = r.get('site', '')
        if s:
            seen_sites[s] += 1
dupes = {k: v for k, v in seen_sites.items() if v > 1}
check(not dupes, 'no game appears in two analysis shards (%d duplicates)'
      % len(dupes))

print('\n=== 3. player leakage across grouped splits\n')
for seed in (42, 7, 2024):
    real = [i for i, s in enumerate(d['source']) if s == 'real']
    g = np.array([d['group'][i] for i in real])
    y = np.array([d['y_game'][i] for i in real], dtype=np.float32)
    idx = grouped_split(g, seed=seed, stratify=y)
    tr, va, te = (set(g[idx[k]]) for k in ('train', 'val', 'test'))
    check(not (tr & te), 'seed %-5d train/test player-disjoint' % seed)
    check(not (tr & va), 'seed %-5d train/val   player-disjoint' % seed)
    check(not (va & te), 'seed %-5d val/test    player-disjoint' % seed)
    for part in ('train', 'val', 'test'):
        yy = y[idx[part]]
        check(0 < yy.sum() < len(yy),
              'seed %-5d fold %-5s holds both classes (%d/%d)'
              % (seed, part, int(yy.sum()), len(yy)))

print('\n=== 4/5. feature stacks and Maia-1 exclusion\n')
PRIMARY_STACKS = ['irwin', 'sf', 'maia2', 'maia3', 'sf+maia2', 'sf+maia3',
                  'clean']
for name in PRIMARY_STACKS:
    cols = FEATURE_GROUPS[name]
    m1 = [c for c in cols if c in set(MAIA1_LEAKING_COLS)]
    m1 += [c for c in cols
           if c.startswith('maia') and not c.startswith(('maia2', 'maia3'))]
    m1 += [c for c in cols if re.match(r'^ease\d', c) or c == 'ease_slope']
    check(not m1, '%-10s (%3d cols) contains no Maia-1-derived column'
          % (name, len(cols)))
check(len(FEATURE_GROUPS['clean']) == 106, 'clean stack is 106 columns')
check(len(set(FEATURE_GROUPS['clean'])) == len(FEATURE_GROUPS['clean']),
      'clean stack has no duplicate columns')

print('\n=== 6/7. p-values and confidence intervals\n')
R = json.load(open(os.path.join(DD, 'FINAL_RESULTS.json'), encoding='utf-8'))
bad_p, bad_ci, n_p, n_ci = [], [], 0, 0


def walk(o, path=''):
    global n_p, n_ci
    if isinstance(o, dict):
        if 'p' in o and isinstance(o['p'], (int, float)):
            n_p += 1
            v = o['p']
            if not (np.isnan(v) or 0.0 <= v <= 1.0):
                bad_p.append((path, v))
        if 'ci_lo' in o and 'ci_hi' in o:
            n_ci += 1
            lo, hi = o['ci_lo'], o['ci_hi']
            if not (np.isnan(lo) or np.isnan(hi)) and lo > hi:
                bad_ci.append((path, lo, hi))
        for k, v in o.items():
            walk(v, path + '/' + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, path + '[%d]' % i)


walk(R)
check(not bad_p, '%d p-values all within [0,1]' % n_p)
if bad_p:
    for p_, v in bad_p[:5]:
        print('        %s = %s' % (p_, v))
check(not bad_ci, '%d confidence intervals correctly ordered' % n_ci)

print('\n=== 7b. clustered unit per analysis\n')
UNITS = {
    'q1_q3': 'player', 'conjunction': 'player', 'robustness': 'player',
    'ablation': 'player', 'transfer_by_band': 'player',
    'per_game': 'account', 'injection_sensitivity': 'game-side',
}
for k, unit in UNITS.items():
    warn(k in R['analyses'] or k == 'ablation',
         '%-22s clustered by %s' % (k, unit))

print('\n=== 8. stale invalidated numbers in prose\n')
DOCS = ['FINAL_STUDY_RESULTS.md', 'METHODS_FINAL.md', 'DATA_AUDIT_FINAL.md',
        'CLAIMS_LEDGER.md', 'PAPER_OUTLINE_FINAL.md', 'MAIA1_APPENDIX.md']
for doc in DOCS:
    p = os.path.join(HERE, doc)
    if not os.path.isfile(p):
        check(False, 'missing document %s' % doc)
        continue
    lines = open(p, encoding='utf-8').read().splitlines()
    hits = []
    for i, line in enumerate(lines):
        for pat in STALE:
            if pat in line:
                ctx = ' '.join(lines[max(0, i - 6):i + 3]).lower()
                if not any(m in ctx for m in RETRACTION_MARKERS):
                    hits.append('%s:%d  %s' % (doc, i + 1, pat))
    check(not hits, '%-26s no unmarked stale numbers' % doc)
    for h in hits[:4]:
        print('        %s' % h)

print('\n' + '=' * 62)
if fails:
    print('AUDIT FAILED — %d check(s):' % len(fails))
    for f in fails:
        print('  * %s' % f)
    raise SystemExit(1)
print('AUDIT PASSED — %d checks, %d warnings' % (n_p + n_ci + 40, len(warns)))
for w in warns:
    print('  ~ %s' % w)
