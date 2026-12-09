#!/usr/bin/env python3
"""
selieri_data.py — loading, example construction and splits for the study.

Two correctness decisions live here, both of which invalidate results if got
wrong.

1. THE EXAMPLE UNIT IS (game, side), NOT (game).
   Irwin's unit is (game, colour) — AnalysedGame.new(gameId, colour, ...) — and
   for good reason. The pilot pooled both colours into one sequence, which
   halved the density of the thing being detected (injected moves are 20.1% of
   the cheater's plies but only 10.0% of all plies) and fed the model a sequence
   alternating between two different players. Splitting by side also means every
   cheat game donates a matched CLEAN example: the opponent, same positions,
   same clock, genuinely innocent.

2. THE SPLIT IS GROUPED BY PLAYER, NOT BY GAME.
   Real games were sampled with up to five per account, so a game-level split
   puts the same player on both sides of it. The model then recognises players
   it has already seen and every metric is inflated. Synthetic games have no
   real players (maia_1500_A appears in all of them), so each synthetic game is
   its own group.
"""

import glob
import json
import os
import re

import numpy as np

# ----------------------------------------------------------------- features

METRICS = ['Rank', 'CPL', 'AdvWP', 'BestWP', 'WCL',
           'Ambiguity05', 'difNextBest', 'difNextWorst', 'Sharpness', 'AvgWCL']
SF_DEPTHS = [10, 15, 20]
MAIA1_LEVELS = [1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900]
MAIA2_PROBES = [1050, 1150, 1250, 1350, 1450, 1550, 1650, 1750, 1850, 1950, 2050]
# Maia-3's grid runs well past 2000 because, unlike the other two, its
# conditioning is still moving there (measured TV distance from a 1200
# reference: 0.127 over 1500-1900, 0.312 over 2200-2600).
MAIA3_PROBES = [1100, 1300, 1500, 1700, 1900, 2100, 2300, 2500]


def _sf_cols():
    cols = [f'SF_D{d}_{m}' for d in SF_DEPTHS for m in METRICS]
    cols += [f'SF_D{d}_WCLdev' for d in SF_DEPTHS]
    return cols


def _maia1_cols():
    cols = [f'maia{lv}_{s}' for lv in MAIA1_LEVELS for s in ('rank', 'prob', 'top1')]
    cols += ['maia_move_rating', 'maia_argmax_level', 'maia_max_prob',
             'maia_entropy', 'maia_prob_slope', 'maia_monotonicity',
             'maia_slope_norm', 'maia_rating_gap']
    return cols


def _maia2_cols():
    cols = [f'maia2{lv}_{s}' for lv in MAIA2_PROBES for s in ('rank', 'prob', 'top1')]
    cols += ['maia2_move_rating', 'maia2_argmax_level', 'maia2_max_prob',
             'maia2_entropy', 'maia2_prob_slope', 'maia2_monotonicity',
             'maia2_slope_norm', 'maia2_rating_gap']
    return cols


def _maia3_cols():
    cols = [f'maia3_{lv}_{s}' for lv in MAIA3_PROBES
            for s in ('rank', 'prob', 'top1')]
    cols += ['maia3_move_rating', 'maia3_argmax_level', 'maia3_max_prob',
             'maia3_entropy', 'maia3_prob_slope', 'maia3_monotonicity',
             'maia3_slope_norm', 'maia3_rating_gap']
    return cols


def _ease_cols():
    return ([f'ease{lv}' for lv in MAIA1_LEVELS] + ['ease_slope']
            + [f'ease2_{lv}' for lv in MAIA2_PROBES] + ['ease2_slope'])


# Feature groups are the ablation ladder. "irwin" is the faithful-as-possible
# Irwin baseline: 8 of its 10 channels (the two timing ones are deliberately
# absent — synthetic clock usage would let the model separate synthetic from
# real rather than cheat from clean).
FEATURE_GROUPS = {
    'irwin':      [f'SF_D20_{m}' for m in
                   ['Rank', 'Ambiguity05', 'AdvWP', 'difNextBest',
                    'difNextWorst', 'WCL', 'AvgWCL']] + ['SF_D20_WCLdev'],
    'sf':         _sf_cols(),
    'sf+ease':    _sf_cols() + _ease_cols(),
    'sf+maia1':   _sf_cols() + _maia1_cols(),
    'sf+maia2':   _sf_cols() + _maia2_cols(),
    'sf+maia3':   _sf_cols() + _maia3_cols(),
    'maia2':      _maia2_cols(),
    'maia3':      _maia3_cols(),

    # THE CLEAN PRIMARY STACK for all confirmatory models.
    #
    # Maia-1 is excluded on two independent grounds, either of which is
    # disqualifying on the synthetic, matched-synthetic and hybrid arms:
    #
    #   1. STRUCTURAL LABEL LEAK. When lc0 omits a move from VerboseMoveStats
    #      the whole Maia-1 block degenerates at once. In arms where Maia-1
    #      generated the "human" moves this happens on 6.16% of injected plies
    #      and 0.00% of clean ones, so `maia1500_prob == 0` is a shortcut that
    #      identifies the label directly. An audit of all 35 columns found 26
    #      implicated (audit_maia1_leak.py) — including the nine
    #      maia<lv>_prob columns, which carry it as an exact 0.0 rather than a
    #      NaN and so survive any missing-value check.
    #   2. GENERATOR/EVALUATOR CIRCULARITY. Maia-1 produced those synthetic
    #      humans. Scoring them with the same model family measures how well a
    #      model recognises its own output, not human likeness.
    #
    # Maia-2 and Maia-3 have neither problem: they emit a full softmax over
    # legal moves (Maia-3 is undefined in 0 of 271,545 plies) and neither
    # generated any game in the corpus.
    'clean':      _sf_cols() + _maia2_cols() + _maia3_cols(),
    'clean-maia': _maia2_cols() + _maia3_cols(),

    # Retained ONLY for the diagnostic appendix that quantifies the artefact,
    # and for secondary/exploratory use on the real arm. Never a primary
    # feature set on a Maia-1-generated arm.
    'all':        _sf_cols() + _maia1_cols() + _maia2_cols() + _maia3_cols()
                  + _ease_cols(),
    'clean+maia1': _sf_cols() + _maia2_cols() + _maia3_cols() + _maia1_cols(),
}

# The Maia-1 columns whose degenerate value tracks the label in generated arms.
# Enumerated by audit_maia1_leak.py; kept here so the exclusion is auditable
# rather than implicit in a feature-group definition.
MAIA1_LEAKING_COLS = (
    [f'maia{lv}_prob' for lv in MAIA1_LEVELS]
    + [f'maia{lv}_rank' for lv in MAIA1_LEVELS]
    + ['maia_move_rating', 'maia_argmax_level', 'maia_max_prob',
       'maia_entropy', 'maia_prob_slope', 'maia_monotonicity',
       'maia_slope_norm', 'maia_rating_gap'])

BAND_EDGES = [(1000, 1300), (1300, 1600), (1600, 1900),
              (1900, 2200), (2200, 2600)]


def band_of(elo):
    if elo is None:
        return 'unknown'
    for lo, hi in BAND_EDGES:
        if lo <= elo < hi:
            return f'{lo}-{hi}'
    return f'{BAND_EDGES[-1][0]}-{BAND_EDGES[-1][1]}' if elo >= BAND_EDGES[-1][0] else 'unknown'


def source_of(shard):
    # The validation shard MUST be its own provenance. It falls through the
    # real_* test by name, and classifying it as 'real' would fold 149 games
    # into the training corpus whose labels mean something entirely different:
    # a side-level "this account was later banned", not an injected per-move
    # cheat label. It carries no injected moves at all, so every one of its
    # examples would enter training as a clean game.
    if shard.startswith('validation'):
        return 'validation'
    if shard.startswith('dose_'):
        # Reviewer-requested dose-response re-injections of real games at five
        # assistance rates. Same hazard as sens_* (defect 22): these duplicate
        # games already in the real arm under different labels, so they must
        # never fall through to 'real'.
        return 'dose_response'
    if shard.startswith('sens_'):
        # Injection-sensitivity re-injections of real games under alternative
        # cheating recipes. They ARE real positions, but they duplicate games
        # already in the real arm under different labels, and the sharded
        # copies (`_p0/_p1/_p2`) duplicate the merged file again. Left
        # unclassified they fall through to 'real' and inflate it from 2,024
        # examples to 3,464, silently changing every split.
        return 'sensitivity'
    if shard.startswith('hybrid_'):
        return 'hybrid'
    if shard.startswith('gen2_'):
        # The matched arm is a separate experimental arm, not more of the same
        # synthetic data: it draws 8-12 ply openings from a held-out donor pool
        # and pairs ratings empirically, which fixes the two confounds
        # (opening distribution, 100% mirror-match pairings) that the unmatched
        # gen_* arm has. Pooling them would make the matched-vs-unmatched
        # comparison impossible, and the name falls through the gen_ test
        # anyway, so without this branch it would be classified as REAL.
        return 'synthetic_matched'
    if shard.startswith('gen_'):
        return 'synthetic'
    return 'real'


# ------------------------------------------------------------------ loading

def _player_index(data_dir):
    """site URL -> (white, black) usernames, for grouped splitting."""
    idx = {}
    for meta in glob.glob(os.path.join(data_dir, 'real_*_meta.jsonl')):
        with open(meta, encoding='utf-8') as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                idx[r.get('site', '')] = ((r.get('white') or '').lower(),
                                          (r.get('black') or '').lower())
    return idx


def load_examples(data_dir, feature_set='all', shards=None, verbose=True,
                  suffix='_v2'):
    """Build one example per (game, side).

    Returns a dict of parallel arrays; `X` is a list of (T, F) float32 arrays.

    `suffix` selects a feature-schema generation: '_v2' reads
    `<shard>_v2_features.jsonl` (Stockfish + Maia-1 + Maia-2 + Maia-3), '' reads
    the v1 files, which have no Maia-3 columns. The two generations sit side by
    side in the same directory, so a bare `*_features.jsonl` glob would match
    both and load every game twice under two different column sets — the
    filtering below is what keeps a run inside one schema.
    """
    cols = FEATURE_GROUPS[feature_set]
    players = _player_index(data_dir)

    out = {k: [] for k in ('X', 'y_move', 'y_game', 'group', 'band', 'source',
                           'shard', 'side', 'elo', 'site', 'game_id')}

    tail = f'{suffix}_features.jsonl'
    paths = sorted(glob.glob(os.path.join(data_dir, f'*{tail}')))
    schemas_seen = set()
    for path in paths:
        shard = os.path.basename(path)[:-len(tail)]
        if not suffix and shard.endswith('_v2'):
            continue                      # a v2 file caught by the bare glob
        if shards and shard not in shards:
            continue
        src = source_of(shard)
        n_ex = 0
        with open(path, encoding='utf-8') as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                schemas_seen.add(r.get('schema', '<v1-unstamped>'))
                n = r.get('moves_count') or 0
                sides = r.get('Side') or []
                if not n or len(sides) != n:
                    continue

                missing = [c for c in cols if c not in r]
                if missing:
                    raise SystemExit(
                        f'{shard}: missing {len(missing)} feature columns, '
                        f'first few: {missing[:4]}')

                mat = np.array([[_num(r[c][i]) for c in cols] for i in range(n)],
                               dtype=np.float32)
                wl = r.get('white_labels') or [0] * n
                bl = r.get('black_labels') or [0] * n
                site = r.get('site', '')
                w_user, b_user = players.get(site, ('', ''))

                for side, tag in ((0, 'W'), (1, 'B')):
                    sel = [i for i in range(n) if (sides[i] == tag)]
                    if len(sel) < 10:
                        continue
                    lab = np.array([(wl[i] if tag == 'W' else bl[i]) for i in sel],
                                   dtype=np.float32)

                    # The validation set carries a SIDE-level target instead of
                    # move labels: which account was later closed is known, which
                    # of their moves were assisted is not. Fall back to the move
                    # labels everywhere else.
                    tgt_key = 'game_target_white' if tag == 'W' else 'game_target_black'
                    if tgt_key in r:
                        y_game = float(r[tgt_key])
                    else:
                        y_game = float(lab.max() > 0)
                    elo = r.get('white_elo' if tag == 'W' else 'black_elo')
                    elo = int(elo) if str(elo).isdigit() else None
                    user = w_user if tag == 'W' else b_user

                    # grouping key: a real account when we know it, otherwise the
                    # game itself (synthetic "players" are the same net in every
                    # game, so grouping by name would collapse them into one)
                    if src == 'real' and user:
                        group = f'user:{user}'
                    else:
                        group = f'game:{shard}:{r.get("game_id")}'

                    out['X'].append(mat[sel])
                    out['y_move'].append(lab)
                    out['y_game'].append(y_game)
                    out['group'].append(group)
                    out['band'].append(band_of(elo))
                    out['source'].append(src)
                    out['shard'].append(shard)
                    out['side'].append(tag)
                    out['elo'].append(elo)
                    out['site'].append(site)
                    out['game_id'].append(r.get('game_id'))
                    n_ex += 1
        if verbose and n_ex:
            print(f'  {shard:22s} {n_ex:5d} examples')

    # A run must sit inside one schema generation. Silently mixing them would
    # produce a feature matrix whose Maia-3 columns are populated for some
    # shards and zero-filled for others, which reads as signal.
    if len(schemas_seen) > 1:
        raise SystemExit(f'mixed feature schemas in {data_dir}: '
                         f'{sorted(schemas_seen)}')
    if verbose and schemas_seen:
        print(f'  schema: {schemas_seen.pop()}  ({len(out["X"])} examples)')

    for k in out:
        if k != 'X' and k != 'y_move':
            out[k] = np.array(out[k], dtype=object if k not in ('y_game',) else np.float32)
    out['cols'] = cols
    return out


def _num(v):
    if v is None:
        return 0.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if np.isfinite(f) else 0.0


# ------------------------------------------------------------------- splits

def grouped_split(groups, seed=42, frac=(0.7, 0.15, 0.15), stratify=None):
    """Split so that no group (player) appears in more than one part."""
    rng = np.random.RandomState(seed)
    uniq = sorted(set(groups))
    rng.shuffle(uniq)

    # Stratify by partitioning EACH CLASS's groups independently and then
    # unioning, so every part holds both classes in proportion.
    #
    # The previous implementation interleaved the two class lists (pos, neg,
    # pos, neg, ...) and then sliced train/val/test as contiguous ranges. That
    # only balances while both lists last: once the shorter one is exhausted
    # the tail of the list is pure single-class, and the test fold is taken
    # from exactly that tail. With 1337 real vs 600 matched groups it produced
    # val and test folds that were 0.0% positive — AUC undefined — and on the
    # main real-arm cheat/clean task it left 31.7% cheat in train against 5.1%
    # in test, i.e. 15 positive examples to score on.
    if stratify is not None:
        by_group = {}
        for g, sv in zip(groups, stratify):
            by_group.setdefault(g, []).append(sv)
        classes = [[g for g in uniq if np.mean(by_group[g]) >= 0.5],
                   [g for g in uniq if np.mean(by_group[g]) < 0.5]]
    else:
        classes = [list(uniq)]

    parts = {'train': set(), 'val': set(), 'test': set()}
    for cls in classes:
        rng.shuffle(cls)
        m = len(cls)
        m_tr = int(round(frac[0] * m))
        m_va = int(round(frac[1] * m))
        # a class with too few groups to fill every part goes to train, rather
        # than silently emptying a fold
        if m >= 3:
            parts['train'].update(cls[:m_tr])
            parts['val'].update(cls[m_tr:m_tr + m_va])
            parts['test'].update(cls[m_tr + m_va:])
        else:
            parts['train'].update(cls)
    idx = {k: np.array([i for i, g in enumerate(groups) if g in v], dtype=int)
           for k, v in parts.items()}
    return idx


def zip_longest_(a, b):
    n = max(len(a), len(b))
    for i in range(n):
        yield (a[i] if i < len(a) else None)
        yield (b[i] if i < len(b) else None)


def describe(data, idx=None):
    sel = np.arange(len(data['y_game'])) if idx is None else idx
    y = data['y_game'][sel]
    print(f'    examples={len(sel):6d}  cheat={int(y.sum()):5d} ({y.mean():.1%})  '
          f'groups={len(set(data["group"][sel]))}')
    for key in ('source', 'band'):
        vals = data[key][sel]
        counts = {}
        for v, lab in zip(vals, y):
            c = counts.setdefault(v, [0, 0])
            c[0] += 1
            c[1] += int(lab)
        parts = '  '.join(f'{k}={v[0]}({v[1]/max(v[0],1):.0%}+)'
                          for k, v in sorted(counts.items()))
        print(f'      {key:7s} {parts}')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--feature-set', default='all', choices=sorted(FEATURE_GROUPS))
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(here, args.data_dir)

    print(f'[selieri_data] feature_set={args.feature_set} '
          f'({len(FEATURE_GROUPS[args.feature_set])} columns)')
    d = load_examples(dd, args.feature_set)
    if not d['X']:
        raise SystemExit('  no extracted features yet')
    print()
    describe(d)
    print()
    idx = grouped_split(d['group'], stratify=d['y_game'])
    for k in ('train', 'val', 'test'):
        print(f'  {k}:')
        describe(d, idx[k])
    # the whole point of the grouped split
    for a in ('train',):
        for b in ('val', 'test'):
            ga = set(d['group'][idx[a]])
            gb = set(d['group'][idx[b]])
            print(f'  group overlap {a}/{b}: {len(ga & gb)} (must be 0)')
