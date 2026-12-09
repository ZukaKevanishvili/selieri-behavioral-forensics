#!/usr/bin/env python3
"""
reviewer_experiments.py — the four high-priority reviewer requests.

Run with --experiment {arch,noninf,attrib_ci,shortcut,all}.

  arch      (req 1) Is the human-likeness gain BiLSTM-specific? Repeat the
                    principal Stockfish vs Stockfish+Maia-2 comparison with two
                    substantially different classifiers.
  noninf    (req 2) Equivalence / non-inferiority test for synthetic-trained vs
                    real-trained transfer, with a PREDEFINED margin.
  attrib_ci (req 3) Clustered bootstrap CIs for the DOMAIN-minus-CHEAT feature
                    family decomposition.
  shortcut  (req 4) Controlled causal ablation of the Maia-1 shortcut: does
                    removing exactly the 26 implicated columns restore transfer?

Everything reuses the FROZEN split (seed 42), the frozen corpus, and the same
clustered-inference machinery. Frozen results are not modified; these are
additions requested in review.
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clustered as C  # noqa: E402
from final_q1q3 import auc_of, move_scores, real_subset  # noqa: E402
from selieri_data import (FEATURE_GROUPS, MAIA1_LEAKING_COLS, MAIA1_LEVELS,
                          grouped_split, load_examples)  # noqa: E402
from train_eval import train  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, '..', 'study_data')
SPLIT_SEED = 42

# ---------------------------------------------------------------------------
# PREDEFINED non-inferiority margin for request 2, fixed BEFORE computing the
# test. delta = 0.01 AUC, chosen because it is smaller than every effect this
# study calls meaningful: corrected sharpness +0.0123, Maia-3 +0.0132, Maia-2
# +0.0155. "Synthetic training loses less AUC than the smallest effect we are
# willing to call an improvement" is therefore the claim being tested. A larger
# margin would permit a loss bigger than the paper's own headline effect.
NI_MARGIN = 0.01
# ---------------------------------------------------------------------------

# The nine Maia-1 columns the audit found NOT implicated: maia<lv>_top1.
MAIA1_NONLEAKING = [c for c in FEATURE_GROUPS['clean+maia1']
                    if c.startswith('maia') and not c.startswith(('maia2', 'maia3'))
                    and c not in set(MAIA1_LEAKING_COLS)]


def slice_cols(d, cols):
    ci = {c: i for i, c in enumerate(d['cols'])}
    missing = [c for c in cols if c not in ci]
    if missing:
        raise SystemExit('missing columns: %s' % missing[:5])
    sel = np.array([ci[c] for c in cols], dtype=int)
    out = dict(d)
    out['X'] = [x[:, sel] for x in d['X']]
    out['cols'] = list(cols)
    return out


def by_source(d, *srcs):
    keep = [i for i, s in enumerate(d['source']) if s in srcs]
    return {k: (v if k == 'cols' else
                ([d['X'][i] for i in keep] if k == 'X' else
                 [d['y_move'][i] for i in keep] if k == 'y_move' else
                 np.array([v[i] for i in keep])))
            for k, v in d.items()}


def flat(d, idx, cols):
    """Per-ply design matrix for non-sequence models."""
    ci = {c: i for i, c in enumerate(d['cols'])}
    sel = np.array([ci[c] for c in cols], dtype=int)
    X, y, g, b = [], [], [], []
    for ex in idx:
        M = np.nan_to_num(d['X'][ex])[:, sel]
        X.append(M)
        y.append(d['y_move'][ex])
        g.extend([str(d['group'][ex])] * M.shape[0])
        b.extend([str(d['band'][ex])] * M.shape[0])
    return (np.concatenate(X), np.concatenate(y).astype(int),
            np.array(g), np.array(b))


# =========================================================== req 1: arch
def exp_arch(args, d, real, idx):
    """Is the Maia-2 gain BiLSTM-specific?"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    print('\n### REQ 1 — architecture robustness\n')
    print('  Two models with a deliberately different inductive bias from the')
    print('  BiLSTM: gradient-boosted trees and an MLP, BOTH classifying each')
    print('  ply INDEPENDENTLY with no sequence context. If the human-likeness')
    print('  gain were an artefact of sequence modelling it should vanish.\n')

    res = {'margin_note': 'per-ply models; no sequence context by design'}
    for stack in ('sf', 'sf+maia2'):
        cols = FEATURE_GROUPS[stack]
        Xtr, ytr, _, _ = flat(real, idx['train'], cols)
        Xte, yte, gte, bte = flat(real, idx['test'], cols)
        res.setdefault('n', {})[stack] = {'train_plies': int(len(ytr)),
                                          'test_plies': int(len(yte)),
                                          'n_cols': len(cols)}
        for mname in ('hist_gradient_boosting', 'mlp'):
            scores = []
            for seed in range(args.seeds):
                if mname == 'hist_gradient_boosting':
                    m = HistGradientBoostingClassifier(
                        max_iter=300, learning_rate=0.08, max_depth=6,
                        early_stopping=True, validation_fraction=0.15,
                        random_state=seed)
                    m.fit(Xtr, ytr)
                    s = m.predict_proba(Xte)[:, 1]
                else:
                    sc = StandardScaler().fit(Xtr)
                    m = MLPClassifier(hidden_layer_sizes=(128, 64),
                                      max_iter=300, early_stopping=True,
                                      random_state=seed)
                    m.fit(sc.transform(Xtr), ytr)
                    s = m.predict_proba(sc.transform(Xte))[:, 1]
                scores.append(s)
            s = np.mean(scores, axis=0)
            np.save(os.path.join(DD, 'arch_%s_%s_scores.npy' % (mname, stack)), s)

            def fn(i, s=s, y=yte):
                return auc_of(y[i], s[i])
            v, info = C.bootstrap(fn, gte, reps=args.reps, seed=91)
            blk = C.summarise(fn(np.arange(len(yte))), v, info,
                              '%s/%s' % (mname, stack), null=0.5)
            res.setdefault(mname, {})[stack] = blk
            print('  %-24s %-9s AUC %s' % (mname, stack, C.fmt(blk)))
        np.save(os.path.join(DD, 'arch_labels.npy'), yte)
        np.save(os.path.join(DD, 'arch_groups.npy'), gte)

    print()
    res['paired_delta'] = {}
    for mname in ('hist_gradient_boosting', 'mlp'):
        a = np.load(os.path.join(DD, 'arch_%s_sf+maia2_scores.npy' % mname))
        b = np.load(os.path.join(DD, 'arch_%s_sf_scores.npy' % mname))
        yte = np.load(os.path.join(DD, 'arch_labels.npy'))
        gte = np.load(os.path.join(DD, 'arch_groups.npy'), allow_pickle=True)
        pt = auc_of(yte, a) - auc_of(yte, b)
        v, info = C.paired_delta(lambda i: auc_of(yte[i], a[i]),
                                 lambda i: auc_of(yte[i], b[i]),
                                 gte, reps=args.reps, seed=92)
        blk = C.summarise(pt, v, info, mname)
        res['paired_delta'][mname] = blk
        print('  %-24s sf+maia2 - sf  %s' % (mname, C.fmt(blk)))
    print('\n  BiLSTM reference (frozen): +0.0155 [0.0064, 0.0260] p=0.001')
    return res


# ====================================================== req 2: non-inferiority
def exp_noninf(args, d, real, idx):
    """Equivalence / non-inferiority of synthetic-trained vs real-trained."""
    print('\n### REQ 2 — non-inferiority of synthetic-trained transfer\n')
    print('  PREDEFINED margin delta = %.3f AUC, fixed before computing:'
          % NI_MARGIN)
    print('  smaller than every effect this study calls meaningful')
    print('  (sharpness +0.0123, Maia-3 +0.0132, Maia-2 +0.0155).\n')

    frames = {}
    for arm, srcs in (('real', ('real',)), ('synthetic', ('synthetic',))):
        tr = real if arm == 'real' else by_source(d, *srcs)
        ti = idx if arm == 'real' else grouped_split(
            tr['group'], seed=SPLIT_SEED, stratify=tr['y_game'])
        fs = []
        for s in range(args.seeds):
            m, sc = train(slice_cols(tr, FEATURE_GROUPS['clean']),
                          ti['train'], ti['val'], mode='move',
                          epochs=args.epochs, seed=s)
            fs.append(move_scores(m, slice_cols(real, FEATURE_GROUPS['clean']),
                                  idx['test'], sc))
        f = fs[0]
        f['score'] = np.mean([x['score'] for x in fs], axis=0)
        frames[arm] = f
        print('  trained %s' % arm)

    lab = frames['real']['label']
    clus = frames['real']['player']
    band = frames['real']['band']
    # in-support bands only: the generator cannot produce play above 1900
    insup = np.array([int(b.split('-')[0]) < 1900 for b in band])
    print('  in-support plies: %d of %d' % (insup.sum(), len(lab)))

    out = {'margin': NI_MARGIN, 'n_in_support_plies': int(insup.sum())}
    for scope, m in (('in_support', insup), ('all_bands', None)):
        y = lab if m is None else lab[m]
        a = frames['synthetic']['score'] if m is None \
            else frames['synthetic']['score'][m]
        b = frames['real']['score'] if m is None \
            else frames['real']['score'][m]
        cl = clus if m is None else clus[m]
        pt = auc_of(y, a) - auc_of(y, b)
        v, info = C.paired_delta(lambda i: auc_of(y[i], a[i]),
                                 lambda i: auc_of(y[i], b[i]),
                                 cl, reps=args.reps, seed=93)
        blk = C.summarise(pt, v, info, 'synthetic - real (%s)' % scope)
        vv = np.asarray(v)[np.isfinite(v)]
        # one-sided 95% lower bound is the 5th percentile of the paired
        # difference distribution; non-inferiority holds if it exceeds -delta
        lo95_1sided = float(np.percentile(vv, 5))
        blk['auc_synthetic'] = float(auc_of(y, a))
        blk['auc_real'] = float(auc_of(y, b))
        blk['one_sided_95_lower_bound'] = lo95_1sided
        blk['non_inferior_at_margin'] = bool(lo95_1sided > -NI_MARGIN)
        blk['equivalent_two_sided'] = bool(blk['ci_lo'] > -NI_MARGIN
                                           and blk['ci_hi'] < NI_MARGIN)
        out[scope] = blk
        print('\n  [%s]  synthetic %.4f vs real %.4f'
              % (scope, blk['auc_synthetic'], blk['auc_real']))
        print('    paired difference %s' % C.fmt(blk))
        print('    one-sided 95%% lower bound %.4f  (margin -%.3f)'
              % (lo95_1sided, NI_MARGIN))
        print('    NON-INFERIOR at delta=%.3f: %s'
              % (NI_MARGIN, 'YES' if blk['non_inferior_at_margin'] else 'NO'))
        print('    two-sided EQUIVALENT within +-%.3f: %s'
              % (NI_MARGIN, 'YES' if blk['equivalent_two_sided'] else 'NO'))
    return out


# ======================================================== req 3: attribution CI
def exp_attrib_ci(args, d, real, idx):
    """Clustered CIs for DOMAIN - CHEAT per feature family."""
    print('\n### REQ 3 — clustered CIs for the DOMAIN/CHEAT decomposition\n')
    print('  DOMAIN and CHEAT are measured on overlapping example sets (real')
    print('  games appear in both), so the two AUCs are NOT independent. The')
    print('  difference is bootstrapped JOINTLY: one resample of the union of')
    print('  groups per replicate, both statistics computed on it, then')
    print('  differenced. Bootstrapping them separately and subtracting would')
    print('  ignore the shared real-game component.\n')

    from q2_attribution import domain_task, eval_game
    dom = domain_task(d)
    di = grouped_split(dom['group'], seed=SPLIT_SEED, stratify=dom['y_game'])
    ri = idx
    out = {'families': {}}

    for fam in ('sf', 'maia2', 'maia3', 'clean'):
        # DOMAIN, game level
        dsc = []
        for s in range(args.seeds):
            m, sc = train(slice_cols(dom, FEATURE_GROUPS[fam]),
                          di['train'], di['val'], mode='game',
                          epochs=args.epochs, seed=s)
            p, yy = eval_game(m, slice_cols(dom, FEATURE_GROUPS[fam]),
                              di['test'], sc)
            dsc.append(p)
        d_s, d_y = np.mean(dsc, axis=0), yy
        d_g = np.array([str(dom['group'][i]) for i in di['test']])

        # CHEAT, move level
        fs = []
        for s in range(args.seeds):
            m, sc = train(slice_cols(real, FEATURE_GROUPS[fam]),
                          ri['train'], ri['val'], mode='move',
                          epochs=args.epochs, seed=s)
            fs.append(move_scores(m, slice_cols(real, FEATURE_GROUPS[fam]),
                                  ri['test'], sc))
        c_s = np.mean([f['score'] for f in fs], axis=0)
        c_y, c_g = fs[0]['label'], fs[0]['player']

        # joint clustered bootstrap over the union of groups
        groups = sorted(set(d_g) | set(c_g))
        gi = {g: k for k, g in enumerate(groups)}
        d_rows = [[] for _ in groups]
        for k, g in enumerate(d_g):
            d_rows[gi[g]].append(k)
        c_rows = [[] for _ in groups]
        for k, g in enumerate(c_g):
            c_rows[gi[g]].append(k)
        d_rows = [np.array(r, dtype=int) for r in d_rows]
        c_rows = [np.array(r, dtype=int) for r in c_rows]

        rng = np.random.RandomState(94)
        diffs, dom_v, cheat_v, degen = [], [], [], 0
        for _ in range(args.reps):
            pick = rng.randint(0, len(groups), size=len(groups))
            di_idx = np.concatenate([d_rows[i] for i in pick
                                     if len(d_rows[i])]) \
                if any(len(d_rows[i]) for i in pick) else np.array([], int)
            ci_idx = np.concatenate([c_rows[i] for i in pick
                                     if len(c_rows[i])]) \
                if any(len(c_rows[i]) for i in pick) else np.array([], int)
            da = auc_of(d_y[di_idx], d_s[di_idx]) if len(di_idx) else np.nan
            ca = auc_of(c_y[ci_idx], c_s[ci_idx]) if len(ci_idx) else np.nan
            if not (np.isfinite(da) and np.isfinite(ca)):
                degen += 1
                continue
            dom_v.append(da)
            cheat_v.append(ca)
            diffs.append(da - ca)

        info = {'n_reps': args.reps, 'n_usable': len(diffs),
                'n_degenerate': degen}
        pt_d = auc_of(d_y, d_s)
        pt_c = auc_of(c_y, c_s)
        blk = C.summarise(pt_d - pt_c, np.asarray(diffs), info,
                          'D-C[%s]' % fam)
        blk['domain_auc'] = float(pt_d)
        blk['domain_ci'] = list(C.ci(np.asarray(dom_v)))
        blk['cheat_auc'] = float(pt_c)
        blk['cheat_ci'] = list(C.ci(np.asarray(cheat_v)))
        out['families'][fam] = blk
        print('  %-8s DOMAIN %.4f [%.4f, %.4f]   CHEAT %.4f [%.4f, %.4f]'
              % (fam, blk['domain_auc'], blk['domain_ci'][0],
                 blk['domain_ci'][1], blk['cheat_auc'], blk['cheat_ci'][0],
                 blk['cheat_ci'][1]))
        print('           D-C %s' % C.fmt(blk))
    return out


# ============================================== req 4: causal shortcut ablation
def exp_shortcut(args, d, real, idx):
    """Does removing exactly the 26 implicated columns restore transfer?"""
    print('\n### REQ 4 — controlled causal ablation of the Maia-1 shortcut\n')
    print('  Three stacks, identical except for which Maia-1 columns are')
    print('  present. If the transfer collapse is caused by the 26 implicated')
    print('  columns, removing exactly those should restore it while keeping')
    print('  the other nine Maia-1 columns.\n')
    print('  leaking columns removed : %d' % len(MAIA1_LEAKING_COLS))
    print('  Maia-1 columns retained : %d  %s\n'
          % (len(MAIA1_NONLEAKING), MAIA1_NONLEAKING[:3]))

    stacks = {
        'clean': FEATURE_GROUPS['clean'],
        'clean+maia1_all': FEATURE_GROUPS['clean+maia1'],
        'clean+maia1_nonleaking': FEATURE_GROUPS['clean'] + MAIA1_NONLEAKING,
    }
    synth = by_source(d, 'synthetic')
    si = grouped_split(synth['group'], seed=SPLIT_SEED,
                       stratify=synth['y_game'])
    out = {'n_leaking_removed': len(MAIA1_LEAKING_COLS),
           'maia1_columns_retained': MAIA1_NONLEAKING, 'stacks': {}}
    frames = {}
    for name, cols in stacks.items():
        fs = []
        for s in range(args.seeds):
            m, sc = train(slice_cols(synth, cols), si['train'], si['val'],
                          mode='move', epochs=args.epochs, seed=s)
            fs.append(move_scores(m, slice_cols(real, cols), idx['test'], sc))
        f = fs[0]
        f['score'] = np.mean([x['score'] for x in fs], axis=0)
        frames[name] = f
        lab, clus = f['label'], f['player']

        def fn(i, s=f['score'], y=lab):
            return auc_of(y[i], s[i])
        v, info = C.bootstrap(fn, clus, reps=args.reps, seed=95)
        blk = C.summarise(fn(np.arange(len(lab))), v, info, name, null=0.5)
        blk['n_cols'] = len(cols)
        out['stacks'][name] = blk
        print('  %-26s (%3d cols) synth->real AUC %s'
              % (name, len(cols), C.fmt(blk)))

    lab = frames['clean']['label']
    clus = frames['clean']['player']
    out['paired'] = {}
    pairs = [('clean+maia1_all - clean', 'clean+maia1_all', 'clean'),
             ('clean+maia1_nonleaking - clean',
              'clean+maia1_nonleaking', 'clean'),
             ('clean+maia1_nonleaking - clean+maia1_all',
              'clean+maia1_nonleaking', 'clean+maia1_all')]
    print()
    for label, hi, lo in pairs:
        a, b = frames[hi]['score'], frames[lo]['score']
        pt = auc_of(lab, a) - auc_of(lab, b)
        v, info = C.paired_delta(lambda i: auc_of(lab[i], a[i]),
                                 lambda i: auc_of(lab[i], b[i]),
                                 clus, reps=args.reps, seed=96)
        blk = C.summarise(pt, v, info, label)
        out['paired'][label] = blk
        print('  %-44s %s' % (label, C.fmt(blk)))

    # recovered fraction: how much of the collapse does removal undo?
    a = out['stacks']['clean']['point']
    b = out['stacks']['clean+maia1_all']['point']
    c = out['stacks']['clean+maia1_nonleaking']['point']
    out['collapse'] = a - b
    out['recovered'] = c - b
    out['recovered_fraction'] = (c - b) / (a - b) if (a - b) != 0 else None
    print('\n  collapse caused by adding all Maia-1 : %+.4f' % (b - a))
    print('  recovered by removing the 26 columns : %+.4f' % (c - b))
    if out['recovered_fraction'] is not None:
        print('  fraction of the collapse recovered    : %.1f%%'
              % (100 * out['recovered_fraction']))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--experiment', default='all',
                    choices=['arch', 'noninf', 'attrib_ci', 'shortcut', 'all'])
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--out', default='../study_data/REVIEWER_RESULTS.json')
    args = ap.parse_args()

    d = load_examples(DD, 'all', verbose=False, suffix='_v2')
    real = real_subset(d)
    idx = grouped_split(real['group'], seed=SPLIT_SEED,
                        stratify=real['y_game'])
    print('  real arm %d examples, frozen split seed %d, test %d examples'
          % (len(real['X']), SPLIT_SEED, len(idx['test'])))

    dest = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    res = json.load(open(dest, encoding='utf-8')) \
        if os.path.isfile(dest) else {}

    todo = ['arch', 'noninf', 'attrib_ci', 'shortcut'] \
        if args.experiment == 'all' else [args.experiment]
    fns = {'arch': exp_arch, 'noninf': exp_noninf,
           'attrib_ci': exp_attrib_ci, 'shortcut': exp_shortcut}
    for name in todo:
        res[name] = fns[name](args, d, real, idx)
        with open(dest, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2, default=float)
        print('\n  saved -> %s' % os.path.basename(dest))


if __name__ == '__main__':
    main()
