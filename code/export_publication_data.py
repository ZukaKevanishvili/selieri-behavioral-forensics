#!/usr/bin/env python3
"""
export_publication_data.py — export FROZEN prediction-level data for figures.

NOTHING IS RETRAINED AND NO MODEL IS RUN. Three kinds of thing are exported and
the distinction matters, so it is carried through the filenames and the README:

  A. SAVED MODEL PREDICTIONS — per-ply scores written to disk by the frozen
     analysis run. Only Q1 has these (FINAL_q1q3_frames.npz).
  B. DETERMINISTIC READS OF FROZEN FEATURES — quantities that are a pure
     function of the extracted feature files with no model involved (the
     conjunction inputs, the Maia-1 degenerate-value rates, the sanctioned-set
     pair structure). Recomputing these cannot change a scientific conclusion;
     they contain no fitted parameters and no randomness.
  C. FROZEN AGGREGATES — where raw predictions were NOT retained, the final
     aggregate numbers are copied verbatim from FINAL_RESULTS.json.

Where predictions were not retained, this script says so explicitly rather than
regenerating them.

The per-ply row order in the saved Q1 frames is reconstructible without a model:
`batches()` with shuffle=False walks idx['test'] in order and emits each
example's plies in order. Game and side identifiers are attached that way, and
the reconstruction is VERIFIED against the saved player/band/elo/ply/label
arrays before anything is written.
"""

import csv
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selieri_data import (MAIA2_PROBES, MAIA3_PROBES, grouped_split,
                          load_examples)  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, '..', 'study_data')
OUT = os.path.join(HERE, '..', 'publication_export')
os.makedirs(OUT, exist_ok=True)

SPLIT_SEED = 42
notes = []


def anon(s, prefix, cache={}):
    """Stable anonymised id. Same input always gives the same output."""
    key = (prefix, s)
    if key not in cache:
        h = hashlib.sha1(('selieri:' + prefix + ':' + str(s)).encode()).hexdigest()
        cache[key] = '%s_%s' % (prefix, h[:10])
    return cache[key]


def write_csv(name, rows, header):
    p = os.path.join(OUT, name)
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print('  wrote %-42s %7d rows' % (name, len(rows)))
    return p


def write_json(name, obj):
    p = os.path.join(OUT, name)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, default=str)
    print('  wrote %-42s' % name)
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


R = json.load(open(os.path.join(DD, 'FINAL_RESULTS.json'), encoding='utf-8'))
A = R['analyses']
written = []

# ==================================================================== 1. Q1
print('\n=== 1. Q1 per-ply predictions (SAVED MODEL PREDICTIONS)\n')
z = np.load(os.path.join(DD, 'FINAL_q1q3_frames.npz'), allow_pickle=True)
stacks = sorted({k.split('__')[0] for k in z.files})
lab = z['sf__label'].astype(float)
n = len(lab)

# --- reconstruct example identity for each ply, then VERIFY it
d = load_examples(DD, 'sf', verbose=False)
keep = [i for i, s in enumerate(d['source']) if s == 'real']
real = {k: (v if k == 'cols' else
            ([d['X'][i] for i in keep] if k == 'X' else
             [d['y_move'][i] for i in keep] if k == 'y_move' else
             np.array([v[i] for i in keep])))
        for k, v in d.items()}
idx = grouped_split(real['group'], seed=SPLIT_SEED, stratify=real['y_game'])

rec = {'player': [], 'band': [], 'elo': [], 'ply': [], 'label': [],
       'site': [], 'side': [], 'game_id': []}
for ex in idx['test']:
    L = len(real['y_move'][ex])
    for t in range(L):
        rec['player'].append(str(real['group'][ex]))
        rec['band'].append(str(real['band'][ex]))
        rec['elo'].append(real['elo'][ex])
        rec['ply'].append(t)
        rec['label'].append(float(real['y_move'][ex][t]))
        rec['site'].append(str(real['site'][ex]))
        rec['side'].append(str(real['side'][ex]))
        rec['game_id'].append(real['game_id'][ex])

ok = (len(rec['ply']) == n
      and np.array_equal(np.array(rec['ply']), z['sf__ply'].astype(int))
      and np.array_equal(np.array(rec['label']), lab)
      and np.array_equal(np.array(rec['player']), z['sf__player'].astype(str))
      and np.array_equal(np.array(rec['band']), z['sf__band'].astype(str)))
print('  row-order reconstruction verified against saved arrays: %s'
      % ('YES' if ok else 'NO'))
if not ok:
    raise SystemExit('reconstruction mismatch — refusing to export mislabelled '
                     'identifiers')

STACK_LABEL = {
    'sf': 'stockfish_all_depths',
    'sf+maia2': 'stockfish_all_depths_plus_maia2',
    'sf+maia3': 'stockfish_all_depths_plus_maia3',
    'clean': 'stockfish_all_depths_plus_maia2_plus_maia3',
    'maia2': 'maia2_only',
    'maia3': 'maia3_only',
}
hdr = (['row', 'player_id', 'game_id', 'site_id', 'side', 'ply', 'elo',
        'rating_band', 'true_label']
       + ['score_' + STACK_LABEL[s] for s in stacks])
rows = []
for i in range(n):
    rows.append([i, anon(rec['player'][i], 'P'), rec['game_id'][i],
                 anon(rec['site'][i], 'G'), rec['side'][i], rec['ply'][i],
                 rec['elo'][i] if rec['elo'][i] is not None else '',
                 rec['band'][i], int(lab[i])]
                + ['%.6f' % float(z['%s__score' % s][i]) for s in stacks])
written.append(write_csv('q1_per_ply_predictions.csv', rows, hdr))

# sanity: AUCs recomputed from the export must match the frozen JSON
from sklearn.metrics import roc_auc_score  # noqa: E402
chk = {}
for s in stacks:
    got = float(roc_auc_score(lab, z['%s__score' % s].astype(float)))
    want = A['q1_q3']['q1'][s]['point']
    chk[STACK_LABEL[s]] = {'auc_from_export': round(got, 6),
                           'auc_in_FINAL_RESULTS': round(want, 6),
                           'match': abs(got - want) < 1e-6}
    print('  %-46s export %.6f vs frozen %.6f  %s'
          % (STACK_LABEL[s], got, want, 'OK' if chk[STACK_LABEL[s]]['match']
             else 'MISMATCH'))
written.append(write_json('q1_auc_crosscheck.json', chk))

notes.append(
    'Q1: per-ply scores are SAVED MODEL PREDICTIONS from the frozen run. '
    'Six stacks were retained. The Irwin baseline and Irwin+sharpness stacks '
    'from the ablation ladder were NOT retained as per-ply predictions '
    '(ablation.py saved aggregates only); their frozen aggregate metrics are '
    'in ablation_aggregates.json.')

# =========================================== 2. Q2 transfer — NOT RETAINED
print('\n=== 2. Q2 transfer per-ply — NOT RETAINED\n')
print('  transfer_by_band.py held its per-ply frames in memory and wrote only')
print('  aggregates. Exporting the frozen aggregate table instead.')
written.append(write_json('q2_transfer_by_band_aggregates.json',
                          A['transfer_by_band']))
notes.append(
    'Q2 transfer: per-ply predictions were NOT retained by the frozen run. '
    'Only the by-band aggregate (AUC + player-clustered CI per arm per band, '
    'with IN/OUT generator-support flags) exists. Regenerating raw predictions '
    'would require retraining four models, which the freeze forbids.')

# ======================================= 3. Q2 attribution — NOT RETAINED
print('\n=== 3. Q2 attribution per-example — NOT RETAINED\n')
written.append(write_json('q2_attribution_aggregates.json', A['q2_attribution']))
notes.append(
    'Q2 attribution: per-example DOMAIN/CHEAT scores were NOT retained. '
    'The frozen aggregate (per-family DOMAIN AUC, CHEAT AUC with clustered CI, '
    'and D-C) is exported.')

# =============================== 4. Maia-1 shortcut: rates + aggregates
print('\n=== 4. Maia-1 shortcut\n')
print('  Per-ply predictions for the maia1 stacks were NOT retained.')
print('  Degenerate-value rates ARE a deterministic function of the frozen')
print('  feature files (no model, no randomness) and are recomputed here.')
import glob  # noqa: E402
import math  # noqa: E402
from selieri_data import MAIA1_LEAKING_COLS, source_of  # noqa: E402

SYN = ('synthetic', 'synthetic_matched', 'hybrid')


def degenerate(col, v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return True
    if not math.isfinite(f):
        return True
    if col.endswith('_prob'):
        return f == 0.0
    if col.endswith('_rank'):
        return f >= 21
    return False


acc = {}
tail = '_v2_features.jsonl'
for path in sorted(glob.glob(os.path.join(DD, '*' + tail))):
    shard = os.path.basename(path)[:-len(tail)]
    arm = source_of(shard)
    if arm == 'sensitivity':
        continue
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        nn = r.get('moves_count') or 0
        wl = r.get('white_labels') or [0] * nn
        bl = r.get('black_labels') or [0] * nn
        for c in MAIA1_LEAKING_COLS:
            v = r.get(c) or []
            if len(v) != nn:
                continue
            a = acc.setdefault((arm, c), [0, 0, 0, 0])
            for i in range(nn):
                dg = degenerate(c, v[i])
                if wl[i] or bl[i]:
                    a[0] += 1
                    a[1] += dg
                else:
                    a[2] += 1
                    a[3] += dg

rows = []
for (arm, col), (i_n, i_d, c_n, c_d) in sorted(acc.items()):
    ir = i_d / i_n if i_n else float('nan')
    cr = c_d / c_n if c_n else float('nan')
    ratio = (ir / cr) if cr > 0 else ''
    rows.append([arm, col, i_n, i_d, round(ir, 6), c_n, c_d, round(cr, 6),
                 ('%.4f' % ratio) if ratio != '' else 'inf' if ir > 0 else '0'])
written.append(write_csv(
    'maia1_degenerate_value_rates.csv', rows,
    ['arm', 'column', 'n_injected_plies', 'n_injected_degenerate',
     'rate_injected', 'n_clean_plies', 'n_clean_degenerate', 'rate_clean',
     'ratio_injected_over_clean']))

short = {k: {kk: vv for kk, vv in v.items() if isinstance(vv, dict)}
         for k, v in A['q2_transfer'].items() if isinstance(v, dict)}
written.append(write_json('maia1_shortcut_aggregates.json', {
    'description': 'Frozen aggregate AUCs for the three-arm shortcut '
                   'diagnostic. Per-ply predictions were NOT retained.',
    'stacks': short,
    'leaking_columns': MAIA1_LEAKING_COLS,
    'n_leaking_columns': len(MAIA1_LEAKING_COLS)}))
notes.append(
    'Maia-1 shortcut: per-ply predictions NOT retained; frozen aggregates '
    'exported. Degenerate-value rates recomputed as a DETERMINISTIC READ of '
    'the frozen feature files (no model, no randomness, no training).')

# ========================= 5. Sanctioned validation — structure + aggregates
print('\n=== 5. Sanctioned validation\n')
print('  Per-example detector scores were NOT retained by pergame_final.py.')
print('  The pair structure IS a deterministic read of the frozen labels/PGN.')
import chess.pgn  # noqa: E402

acct = {}
with open(os.path.join(DD, 'validation_banned_games.pgn'), encoding='utf-8') as f:
    while True:
        g = chess.pgn.read_game(f)
        if g is None:
            break
        s = g.headers.get('Site', '')
        acct[(s, 'W')] = (g.headers.get('White') or '').lower()
        acct[(s, 'B')] = (g.headers.get('Black') or '').lower()
        acct[(s, 'welo')] = g.headers.get('WhiteElo', '')
        acct[(s, 'belo')] = g.headers.get('BlackElo', '')

rows = []
for line in open(os.path.join(DD, 'validation_banned_labels.jsonl'),
                 encoding='utf-8'):
    r = json.loads(line)
    site = r.get('site', '')
    for side, tgt in (('W', int(r.get('game_target_white', 0))),
                      ('B', int(r.get('game_target_black', 0)))):
        user = acct.get((site, side), '')
        elo = acct.get((site, 'welo' if side == 'W' else 'belo'), '')
        rows.append([anon(user, 'A'), anon(site, 'G'), side, tgt,
                     anon(site, 'PAIR'), elo, r.get('moves_count'),
                     r.get('time_control', '')])
written.append(write_csv(
    'sanctioned_validation_structure.csv', rows,
    ['account_id', 'game_id', 'side', 'sanctioned_label', 'same_game_pair_id',
     'elo', 'moves_count', 'time_control']))
written.append(write_json('sanctioned_validation_aggregates.json',
                          A['per_game']))
notes.append(
    'Sanctioned validation: per-example detector scores were NOT retained. '
    'The evaluation STRUCTURE (account, game, side, label, same-game pair id) '
    'is exported as a deterministic read of frozen labels and PGN headers, '
    'together with the frozen aggregate results (account-clustered AUC, paired '
    'within-game statistics, score means and sds per arm).')

# ================================== 6. Conjunction inputs (deterministic)
print('\n=== 6. Conjunction inputs (DETERMINISTIC READ of frozen features)\n')
dall = load_examples(DD, 'all', verbose=False)
ci = {c: i for i, c in enumerate(dall['cols'])}
sf_rank = ci['SF_D20_Rank']
m2 = {lv: ci['maia2%d_prob' % lv] for lv in MAIA2_PROBES}
m3 = {lv: ci['maia3_%d_prob' % lv] for lv in MAIA3_PROBES}
rows = []
for i, src in enumerate(dall['source']):
    if src != 'real':
        continue
    elo = dall['elo'][i]
    if elo is None:
        continue
    c2 = m2[min(MAIA2_PROBES, key=lambda lv: abs(lv - elo))]
    c3 = m3[min(MAIA3_PROBES, key=lambda lv: abs(lv - elo))]
    X, y = dall['X'][i], dall['y_move'][i]
    for t in range(len(y)):
        rows.append([anon(str(dall['group'][i]), 'P'),
                     anon(str(dall['site'][i]), 'G'), dall['side'][i], t,
                     elo, str(dall['band'][i]), int(y[t]),
                     1 if float(X[t, sf_rank]) == 1.0 else 0,
                     '%.6f' % float(X[t, c2]), '%.6f' % float(X[t, c3])])
written.append(write_csv(
    'conjunction_inputs_real_arm.csv', rows,
    ['player_id', 'game_id', 'side', 'ply', 'elo', 'rating_band',
     'injected_label', 'stockfish_d20_top1', 'maia2_prob_nearest_probe',
     'maia3_prob_nearest_probe']))
notes.append(
    'Conjunction: exported as a DETERMINISTIC READ of the frozen feature '
    'files. No model is involved — these are the raw inputs to the descriptive '
    'zone analysis (Stockfish depth-20 top-1 flag and the human-model '
    'probability at the probe nearest the player rating).')

written.append(write_json('conjunction_aggregates.json', A['conjunction']))
written.append(write_json('ablation_aggregates.json', A['ablation']))
written.append(write_json('q1_q3_aggregates.json', A['q1_q3']))

# ------------------------------------------------------------- checksums
sums = {os.path.basename(p): sha256(p) for p in written}
write_json('CHECKSUMS.sha256.json', sums)
print('\n  %d files exported' % (len(written) + 1))
with open(os.path.join(OUT, '_notes.json'), 'w', encoding='utf-8') as f:
    json.dump(notes, f, indent=2)
