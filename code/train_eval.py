#!/usr/bin/env python3
"""
train_eval.py — the three questions this study exists to answer.

Q1  Are Maia's parameters any good?
    Ablation over feature groups. The pilot's answer collapsed once Stockfish
    was given its depth tiers (per-game benefit +0.0233 -> +0.0107, per-move
    +0.0081 -> -0.0007), so the ladder here starts from a faithful Irwin
    baseline and adds one channel at a time.

Q2  Are Maia-generated games a proper substitute for human games?
    (a) domain separability — can a classifier tell synthetic from real at all?
    (b) transfer — train on synthetic, test on real, against the in-domain
        ceiling. A good substitute loses little.

Q3  Does "high Stockfish agreement, low Maia agreement" flag cheaters?
    The thesis, tested directly and at the move level: each channel alone
    against the conjunction. If the conjunction does not beat the better single
    channel, the thesis does not hold however good the full model looks.

Headline metric is NOT aggregate AUC. The claim is about a subgroup (strong
legitimate players) and an error type (false positives), so the number that
matters is FPR on clean players at fixed TPR, per rating band.

Usage
-----
  python train_eval.py --experiment q1
  python train_eval.py --experiment all --epochs 30
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selieri_data import (FEATURE_GROUPS, load_examples, grouped_split,  # noqa: E402
                          describe)

DEVICE = torch.device('cpu')


# --------------------------------------------------------------------- model

class BiLSTM(nn.Module):
    """Shared trunk; per-move head scores every ply, per-game head pools first."""

    def __init__(self, n_features, hidden=96, layers=2, dropout=0.3, mode='move'):
        super().__init__()
        self.mode = mode
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        mask = (torch.arange(out.size(1))[None, :] < lengths[:, None])
        if self.mode == 'move':
            return self.head(out).squeeze(-1), mask
        pooled = (out * mask.unsqueeze(-1).float()).sum(1) / mask.unsqueeze(-1).float().sum(1)
        return self.head(pooled).squeeze(-1), mask


def batches(data, idx, scaler, bs=32, shuffle=True, seed=0):
    order = np.array(idx)
    if shuffle:
        np.random.RandomState(seed).shuffle(order)
    for i in range(0, len(order), bs):
        sel = order[i:i + bs]
        seqs = [np.nan_to_num(data['X'][j]) for j in sel]
        seqs = [(s - scaler[0]) / scaler[1] for s in seqs]
        lens = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        T, F = lens.max().item(), seqs[0].shape[1]
        x = torch.zeros(len(seqs), T, F)
        ym = torch.zeros(len(seqs), T)
        for k, s in enumerate(seqs):
            x[k, :len(s)] = torch.tensor(s, dtype=torch.float32)
            ym[k, :len(s)] = torch.tensor(data['y_move'][sel[k]])
        yg = torch.tensor([data['y_game'][j] for j in sel], dtype=torch.float32)
        yield x, lens, ym, yg, sel


def fit_scaler(data, idx):
    allm = np.concatenate([np.nan_to_num(data['X'][i]) for i in idx], axis=0)
    mu, sd = allm.mean(0), allm.std(0)
    sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def train(data, tr, va, mode='move', epochs=25, patience=6, lr=1e-3, seed=0,
          verbose=False):
    torch.manual_seed(seed)
    scaler = fit_scaler(data, tr)
    n_f = data['X'][0].shape[1]
    model = BiLSTM(n_f, mode=mode).to(DEVICE)

    if mode == 'move':
        flat = np.concatenate([data['y_move'][i] for i in tr])
    else:
        flat = data['y_game'][tr]
    pos_w = float((flat == 0).sum()) / max(float((flat == 1).sum()), 1.0)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w]), reduction='none')
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best, best_state, bad = float('inf'), None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for x, lens, ym, yg, _ in batches(data, tr, scaler, seed=seed + ep):
            logits, mask = model(x, lens)
            if mode == 'move':
                loss = (crit(logits, ym) * mask.float()).sum() / mask.float().sum()
            else:
                loss = crit(logits, yg).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        tot, nb = 0.0, 0
        with torch.no_grad():
            for x, lens, ym, yg, _ in batches(data, va, scaler, shuffle=False):
                logits, mask = model(x, lens)
                if mode == 'move':
                    l = (crit(logits, ym) * mask.float()).sum() / mask.float().sum()
                else:
                    l = crit(logits, yg).mean()
                tot += l.item()
                nb += 1
        vl = tot / max(nb, 1)
        if verbose:
            print(f'      ep{ep:3d} val_loss={vl:.4f}')
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model, scaler


def predict(model, data, idx, scaler, mode='move'):
    """-> per-example score (max over moves for the move model) and label."""
    model.eval()
    sc, yg, ym_all, ymove_sc = [], [], [], []
    with torch.no_grad():
        for x, lens, ym, y, sel in batches(data, idx, scaler, shuffle=False):
            logits, mask = model(x, lens)
            if mode == 'move':
                p = torch.sigmoid(logits)
                for k in range(len(sel)):
                    L = lens[k].item()
                    sc.append(float(p[k, :L].max()))
                    ymove_sc.extend(p[k, :L].tolist())
                    ym_all.extend(ym[k, :L].tolist())
            else:
                p = torch.sigmoid(logits)
                sc.extend(p.tolist())
            yg.extend(y.tolist())
    return (np.array(sc), np.array(yg),
            np.array(ymove_sc), np.array(ym_all))


# ------------------------------------------------------------------ metrics

def fpr_at_tpr(y, s, target_tpr=0.90):
    """False-positive rate at the threshold that first reaches target TPR."""
    y = np.asarray(y)
    s = np.asarray(s)
    if y.sum() == 0 or (1 - y).sum() == 0:
        return float('nan')
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    tpr = tp / y.sum()
    fpr = fp / (1 - y).sum()
    hit = np.searchsorted(tpr, target_tpr, side='left')
    if hit >= len(fpr):
        return 1.0
    return float(fpr[hit])


def score_block(y, s, prefix='  '):
    out = {}
    try:
        out['auc'] = roc_auc_score(y, s)
    except ValueError:
        out['auc'] = float('nan')
    try:
        out['pr_auc'] = average_precision_score(y, s)
    except ValueError:
        out['pr_auc'] = float('nan')
    out['fpr@90'] = fpr_at_tpr(y, s, 0.90)
    out['fpr@95'] = fpr_at_tpr(y, s, 0.95)
    return out


def per_band(data, idx, scores, labels, target=0.90):
    bands = data['band'][idx]
    rows = []
    for b in sorted(set(bands)):
        m = bands == b
        if m.sum() < 10 or labels[m].sum() == 0 or (1 - labels[m]).sum() == 0:
            continue
        rows.append((b, int(m.sum()), roc_auc_score(labels[m], scores[m]),
                     fpr_at_tpr(labels[m], scores[m], target)))
    return rows


def restrict(d, source):
    """Keep only examples of one provenance.

    Pooling real and synthetic is not safe here: Q2 measured real-vs-synthetic
    separability at AUC 0.991 and synthetic->real transfer at 0.501, so a model
    is free to learn source-specific rules and the pooled score reflects no
    deployable setting.
    """
    if source == 'all':
        return d
    keep = [i for i, s in enumerate(d['source']) if s == source]
    return {k: (v if k == 'cols' else
                ([d['X'][i] for i in keep] if k == 'X' else
                 [d['y_move'][i] for i in keep] if k == 'y_move' else
                 np.array([v[i] for i in keep])))
            for k, v in d.items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--suffix', default='_v2',
                    help="feature-schema generation: '_v2' (with "
                         "Maia-3) or '' for the v1 files")
    ap.add_argument('--experiment', default='q1',
                    choices=['q1', 'q2', 'q3', 'all'])
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--mode', default='move', choices=['move', 'game'])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--seeds', type=int, default=1,
                    help='repeat each arm over N seeds and report mean +/- sd. '
                         'A single run on a small test set cannot separate the '
                         'arms: the bands hold 21-54 examples at ~14% positive, '
                         'so 3-7 positives decide each AUC.')
    ap.add_argument('--out', default='../study_data/results.json')
    ap.add_argument('--band', default='all',
                    help='restrict to one rating band. The Maia contribution is '
                         'concentrated at high Elo (0.5727 at 1000-1300 vs '
                         '0.7039 at 2200-2600), so a pooled ablation averages '
                         'the effect away.')
    ap.add_argument('--source', default='all',
                    choices=['all', 'real', 'synthetic',
                             'synthetic_matched', 'hybrid'],
                    help='restrict to one provenance. Q2 showed a synthetic-'
                         'trained model transfers to real games at chance '
                         '(0.501), so pooled numbers describe no real setting.')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(here, args.data_dir)
    results = {}

    print('=' * 66)
    print('  SELIERI — training and evaluation')
    print('=' * 66)

    # --------------------------------------------------------------- Q1
    if args.experiment in ('q1', 'all'):
        print('\n### Q1  Do the Maia channels add anything over Stockfish?\n')
        ladder = ['irwin', 'sf', 'sf+ease', 'sf+maia1', 'sf+maia2', 'all']
        rows = []
        print(f'  source={args.source}  band={args.band}  seeds={args.seeds}')
        print()
        print(f'  {"features":10s} {"n":>4s}  {"AUC":>16s}  {"FPR@90":>16s}')
        print('  ' + '-' * 54)
        for fs in ladder:
            d = load_examples(dd, fs, verbose=False, suffix=args.suffix)
            if not d['X']:
                print('  no features extracted yet')
                break
            d = restrict(d, args.source)
            if args.band != 'all':
                keep = [i for i, b in enumerate(d['band']) if b == args.band]
                import numpy as _np
                d = {k: (v if k == 'cols' else
                         ([d['X'][i] for i in keep] if k == 'X' else
                          [d['y_move'][i] for i in keep] if k == 'y_move' else
                          _np.array([v[i] for i in keep])))
                     for k, v in d.items()}
            if not d['X']:
                print(f'  no {args.source} examples in band {args.band}')
                break
            aucs, fprs = [], []
            for k in range(args.seeds):
                sd = args.seed + 1000 * k
                idx = grouped_split(d['group'], seed=sd, stratify=d['y_game'])
                model, sc = train(d, idx['train'], idx['val'], mode=args.mode,
                                  epochs=args.epochs, seed=sd)
                sco, y, _, _ = predict(model, d, idx['test'], sc, mode=args.mode)
                m = score_block(y, sco)
                aucs.append(m['auc'])
                fprs.append(m['fpr@90'])
            a, f_ = np.array(aucs), np.array(fprs)
            rows.append((fs, len(FEATURE_GROUPS[fs]),
                         {'auc_mean': float(a.mean()), 'auc_sd': float(a.std()),
                          'fpr_mean': float(f_.mean()), 'fpr_sd': float(f_.std()),
                          'aucs': aucs, 'fprs': fprs}))
            print(f'  {fs:10s} {len(FEATURE_GROUPS[fs]):4d}  '
                  f'{a.mean():.4f} +/- {a.std():.4f}  '
                  f'{f_.mean():.4f} +/- {f_.std():.4f}')
        results['q1'] = [{'features': f, 'n': n, **m} for f, n, m in rows]

    # --------------------------------------------------------------- Q2
    if args.experiment in ('q2', 'all'):
        print('\n### Q2  Are Maia-generated games a substitute for human games?\n')
        d = load_examples(dd, 'all', verbose=False, suffix=args.suffix)
        if d['X']:
            src = d['source']
            real = np.where(src == 'real')[0]
            synth = np.where(src == 'synthetic')[0]
            print(f'  real={len(real)}  synthetic={len(synth)}')

            if len(real) > 40 and len(synth) > 40:
                # (a) domain separability: can a model tell them apart at all?
                dom = dict(d)
                sel = np.concatenate([real, synth])
                dom = {k: (v if k == 'cols' else
                           ([d['X'][i] for i in sel] if k == 'X' else
                            [d['y_move'][i] for i in sel] if k == 'y_move' else
                            np.array([v[i] for i in sel])))
                       for k, v in d.items()}
                dom['y_game'] = np.array([0.0] * len(real) + [1.0] * len(synth),
                                         dtype=np.float32)
                dom['y_move'] = [np.full(len(x), lbl, dtype=np.float32)
                                 for x, lbl in zip(dom['X'], dom['y_game'])]
                di = grouped_split(dom['group'], seed=args.seed,
                                   stratify=dom['y_game'])
                mdl, sc = train(dom, di['train'], di['val'], mode='game',
                                epochs=args.epochs, seed=args.seed)
                s, y, _, _ = predict(mdl, dom, di['test'], sc, mode='game')
                sep = score_block(y, s)
                print(f'  (a) real-vs-synthetic AUC = {sep["auc"]:.4f}')
                print('      0.5 = indistinguishable (ideal). Near 1.0 means the')
                print('      features carry provenance and Q1/Q3 are suspect.')
                results['q2_separability'] = sep

                # (b) transfer: synthetic-trained, real-tested vs real-trained
                def sub(indices):
                    return {k: (v if k == 'cols' else
                                ([d['X'][i] for i in indices] if k == 'X' else
                                 [d['y_move'][i] for i in indices] if k == 'y_move' else
                                 np.array([v[i] for i in indices])))
                            for k, v in d.items()}
                R, S = sub(real), sub(synth)
                ri = grouped_split(R['group'], seed=args.seed, stratify=R['y_game'])
                si = grouped_split(S['group'], seed=args.seed, stratify=S['y_game'])

                m_r, sc_r = train(R, ri['train'], ri['val'], mode=args.mode,
                                  epochs=args.epochs, seed=args.seed)
                s1, y1, _, _ = predict(m_r, R, ri['test'], sc_r, mode=args.mode)
                in_dom = score_block(y1, s1)

                m_s, sc_s = train(S, si['train'], si['val'], mode=args.mode,
                                  epochs=args.epochs, seed=args.seed)
                s2, y2, _, _ = predict(m_s, R, ri['test'], sc_s, mode=args.mode)
                trans = score_block(y2, s2)

                print(f'  (b) real-trained  -> real test : AUC={in_dom["auc"]:.4f}')
                print(f'      synth-trained -> real test : AUC={trans["auc"]:.4f}')
                print(f'      transfer gap = {in_dom["auc"] - trans["auc"]:+.4f} '
                      f'(small gap = good substitute)')
                results['q2_transfer'] = {'in_domain': in_dom, 'transfer': trans}
            else:
                print('  not enough of both sources extracted yet')

    # --------------------------------------------------------------- Q3
    if args.experiment in ('q3', 'all'):
        print('\n### Q3  Is "high Stockfish, low Maia" the flag?\n')
        d = load_examples(dd, 'all', verbose=False, suffix=args.suffix)
        d = restrict(d, args.source)
        if d['X']:
            cols = d['cols']
            ci = {c: i for i, c in enumerate(cols)}
            need = ['SF_D20_Rank', 'maia1900_prob', 'maia2_1950_prob'.replace('_1950', '1950')]
            have = [c for c in need if c in ci]
            X = np.concatenate([np.nan_to_num(x) for x in d['X']], axis=0)
            Y = np.concatenate(d['y_move'])

            # engine agreement: rank 1 is perfect agreement, so invert
            sf = 1.0 / np.maximum(X[:, ci['SF_D20_Rank']], 1.0)
            maia = X[:, ci['maia1900_prob']] if 'maia1900_prob' in ci else None
            if maia is None:
                print('  Maia columns absent; skipping')
            else:
                print(f'  moves={len(Y):,}  engine-assisted={int(Y.sum()):,} '
                      f'({Y.mean():.1%})')
                print()
                print(f'  {"channel":32s} {"AUC":>7s}  {"FPR@90":>7s}')
                print('  ' + '-' * 50)
                single = {}
                for name, v in (('Stockfish agreement alone', sf),
                                ('Maia agreement alone (inverted)', -maia)):
                    m = score_block(Y, v)
                    single[name] = m['auc']
                    print(f'  {name:32s} {m["auc"]:7.4f}  {m["fpr@90"]:7.4f}')

                # the conjunction the thesis names
                conj = sf * (1.0 - maia)
                mc = score_block(Y, conj)
                print(f'  {"CONJUNCTION  sf x (1-maia)":32s} {mc["auc"]:7.4f}  '
                      f'{mc["fpr@90"]:7.4f}')
                best_single = max(single.values())
                print()
                print(f'  best single channel = {best_single:.4f}')
                print(f'  conjunction         = {mc["auc"]:.4f}  '
                      f'({mc["auc"] - best_single:+.4f})')
                print()
                if mc['auc'] > best_single + 0.005:
                    print('  => the conjunction beats either channel alone: the')
                    print('     thesis holds at move level on this corpus.')
                else:
                    print('  => the conjunction does NOT beat the better single')
                    print('     channel. On this corpus the thesis does not hold,')
                    print('     whatever the full model scores.')
                results['q3'] = {'single': single, 'conjunction': mc}

                # the "cheater zone", as a contingency table
                sf_hi = sf >= np.median(sf)
                ma_lo = maia <= np.median(maia)
                print()
                print('  cheat rate by quadrant (median splits):')
                for a, la in ((sf_hi, 'SF high'), (~sf_hi, 'SF low')):
                    for b, lb in ((ma_lo, 'Maia low'), (~ma_lo, 'Maia high')):
                        m = a & b
                        if m.sum():
                            print(f'    {la:8s} {lb:10s} n={int(m.sum()):7d}  '
                                  f'cheat={Y[m].mean():.2%}')

    out = args.out if os.path.isabs(args.out) else os.path.join(here, args.out)
    if results:
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=float)
        print(f'\n  results -> {out}')
