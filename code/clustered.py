#!/usr/bin/env python3
"""
clustered.py — player-clustered resampling inference.

Moves are not independent observations. A player contributes tens or hundreds
of plies that share their style, their opening repertoire and their opponent
pool, so treating plies as i.i.d. understates uncertainty badly. Every interval
and every p-value in the study resamples PLAYERS with replacement and carries
all of that player's moves along.

Model seeds are a stability check on the optimiser, not scientific replicates:
twelve seeds are twelve draws from one fitted model, not twelve independent
observations of an effect. They never enter an interval or a test here.

The p-value implementation is deliberately explicit about its failure modes,
all of which were live bugs at some point:

  * a two-sided bootstrap p can exceed 1 if the atom at zero is counted on both
    tails (observed: 1.0353). Half-weighting the atom and clipping fixes it.
  * replicates can be degenerate — a resample in which some player set yields a
    single class, so AUC is undefined. Those are dropped and COUNTED, never
    silently treated as zero.
  * with everything degenerate the answer is "no estimate", not p = 1.
"""

import numpy as np

# A resample that leaves fewer than this many usable replicates cannot support
# an interval; reporting one anyway would invent precision.
MIN_USABLE_REPS = 100


def cluster_rows(clusters):
    """Precompute row indices per cluster.

    Hoisted out of the resampling loop deliberately: rebuilding this per
    replicate made the unique/flatnonzero pass dominate a 2000-rep bootstrap,
    and it is identical on every replicate.
    """
    uniq, inv = np.unique(clusters, return_inverse=True)
    order = np.argsort(inv, kind='stable')
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    return [order[bounds[k]:bounds[k + 1]] for k in range(len(uniq))]


def cluster_resample(clusters, rng, rows=None):
    """Resample cluster labels with replacement -> row indices.

    Returns the concatenated row indices of the drawn clusters, so a player
    drawn twice contributes their moves twice, which is what carries the
    within-player correlation into the interval.
    """
    rows = cluster_rows(clusters) if rows is None else rows
    pick = rng.randint(0, len(rows), size=len(rows))
    return np.concatenate([rows[i] for i in pick])


def bootstrap(stat_fn, clusters, reps=2000, seed=0, return_reps=False):
    """Player-clustered bootstrap of an arbitrary statistic.

    `stat_fn(idx)` receives row indices and returns a float, or NaN when the
    resample cannot support the statistic (e.g. one class present).
    """
    rng = np.random.RandomState(seed)
    rows = cluster_rows(clusters)
    vals, degenerate = [], 0
    for _ in range(reps):
        idx = cluster_resample(clusters, rng, rows)
        try:
            v = stat_fn(idx)
        except Exception:
            v = float('nan')
        if v is None or not np.isfinite(v):
            degenerate += 1
        else:
            vals.append(float(v))
    out = {'n_reps': reps, 'n_usable': len(vals), 'n_degenerate': degenerate}
    if return_reps:
        out['reps'] = vals
    return np.asarray(vals, dtype=float), out


def ci(vals, lo=2.5, hi=97.5):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < MIN_USABLE_REPS:
        return (float('nan'), float('nan'))
    return (float(np.percentile(v, lo)), float(np.percentile(v, hi)))


def boot_p(vals):
    """Two-sided bootstrap p that a quantity differs from zero.

    Half-weights the atom at exactly zero so the two tails cannot double-count
    it — the bug that once produced p = 1.0353 — and clips to [0, 1].
    """
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < MIN_USABLE_REPS:
        return float('nan')
    atom = 0.5 * float((v == 0).mean())
    lo = float((v < 0).mean()) + atom
    hi = float((v > 0).mean()) + atom
    p = 2.0 * min(lo, hi)
    return float(min(1.0, max(0.0, p)))


def summarise(point, vals, info, name='', null=0.0):
    """Point estimate + clustered CI + p, with the degenerate count kept.

    `null` is the value the statistic takes under the null hypothesis, and it
    is NOT always zero. For an AUC or a "fraction scored higher" the null is
    0.5, and testing such a statistic against zero asks whether a classifier
    beats a coin that always says no — which every classifier does, so the
    test returns p = 0.0000 regardless of whether the result means anything.
    Differences and slopes keep the default null of 0.
    """
    lo, hi = ci(vals)
    v = np.asarray(vals, dtype=float)
    return {
        'name': name,
        'point': None if point is None else float(point),
        'ci_lo': lo, 'ci_hi': hi,
        'null': float(null),
        'p': boot_p(v - null),
        'boot_mean': float(np.mean(vals)) if vals.size else float('nan'),
        'n_reps': info['n_reps'], 'n_usable': info['n_usable'],
        'n_degenerate': info['n_degenerate'],
        'usable_frac': info['n_usable'] / max(info['n_reps'], 1),
    }


def fmt(s, digits=4):
    if s is None:
        return 'n/a'
    pt = s.get('point')
    body = ('%.*f' % (digits, pt)) if pt is not None and np.isfinite(pt) else '  n/a '
    if np.isfinite(s['ci_lo']):
        body += ' [%.*f, %.*f]' % (digits, s['ci_lo'], digits, s['ci_hi'])
    else:
        body += ' [CI unavailable]'
    if s.get('p') is not None and np.isfinite(s['p']):
        n = s.get('null', 0.0)
        body += ' p=%.4f' % s['p'] + ('' if not n else ' (vs %.2f)' % n)
    if s['n_degenerate']:
        body += ' (%d/%d degenerate)' % (s['n_degenerate'], s['n_reps'])
    return body


def paired_delta(stat_a, stat_b, clusters, reps=2000, seed=0):
    """CI and p for stat_a - stat_b on the SAME resamples.

    Pairing matters: the two feature sets are scored on identical players, so
    resampling them jointly removes the between-player variance that dominates
    each one separately and would otherwise swamp the difference.
    """
    rng = np.random.RandomState(seed)
    rows = cluster_rows(clusters)
    diffs, degenerate = [], 0
    for _ in range(reps):
        idx = cluster_resample(clusters, rng, rows)
        try:
            a, b = stat_a(idx), stat_b(idx)
        except Exception:
            a = b = float('nan')
        if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
            degenerate += 1
        else:
            diffs.append(float(a) - float(b))
    v = np.asarray(diffs, dtype=float)
    return v, {'n_reps': reps, 'n_usable': len(diffs),
               'n_degenerate': degenerate}
