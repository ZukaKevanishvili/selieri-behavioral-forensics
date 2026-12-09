"""Redraw Figures 2-9 at print size (300 dpi, 9-10 pt type) from the frozen
publication export (and the revision results for the added Figure 4 row).
Figure 1 (design diagram) is redrawn too, with the same content."""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PE = os.path.join(HERE, '..', 'publication_export')
R2 = os.path.join(HERE, '..', 'study_data', 'review2')
OUT = os.path.join(HERE, 'figures')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.titlesize': 10,
    'axes.labelsize': 9.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'legend.fontsize': 8.5, 'axes.spines.top': False,
    'axes.spines.right': False, 'savefig.dpi': 300, 'lines.linewidth': 1.6,
})
C = {'sf': '#1f4e79', 'm2': '#c55a11', 'm3': '#548235', 'grey': '#7f7f7f',
     'hyb': '#a5243d'}
SIZES = {}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches='tight',
                pad_inches=0.03)
    w, h = fig.get_size_inches()
    SIZES[name] = (float(w), float(h))
    plt.close(fig)


def J(*p):
    return json.load(open(os.path.join(*p), encoding='utf-8'))


def err(ax, x, b, **kw):
    ax.errorbar(x, b['point'], yerr=[[b['point'] - b['ci_lo']],
                                     [b['ci_hi'] - b['point']]],
                fmt='o', capsize=3, ms=5, **kw)


# ------------------------------------------------------------- Figure 1
def fig1():
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.axis('off')
    rows = [
        [('Real human games', 'original legal trajectory,\nplayer-grouped split'),
         ('Matched counterfactual', 'score human or injected\nmove in the same position'),
         ('Move-level task', 'exact injected-vs-clean label,\nlow-FPR evaluation')],
        [('Maia-generated play', 'synthetic self-play and\nmatched synthetic openings'),
         ('Generated assistance', 'counterfactual synthetic or\nplayed-out hybrid trajectory'),
         ('Transfer tests', 'train on generated data,\ntest on held-out real fold')],
        [('Weak external set', 'later-sanctioned accounts\nvs same-game opponents'),
         ('Whole-game validation', 'account-clustered ranking,\ncorroborative, not ground truth')],
    ]
    bw, bh = 0.30, 0.25
    for r, row in enumerate(rows):
        y = 0.80 - r * 0.33
        xs = [0.0, 0.35, 0.70] if len(row) == 3 else [0.175, 0.525]
        for k, (t, s) in enumerate(row):
            x = xs[k]
            ax.add_patch(plt.Rectangle((x, y - bh / 2), bw, bh, fill=False,
                                       lw=1.0, ec='black'))
            ax.text(x + bw / 2, y + 0.065, t, ha='center', va='center',
                    fontsize=8.2, weight='bold')
            ax.text(x + bw / 2, y - 0.045, s, ha='center', va='center',
                    fontsize=7.2, linespacing=1.15)
            if k < len(row) - 1:
                ax.annotate('', xy=(xs[k + 1], y), xytext=(x + bw, y),
                            arrowprops=dict(arrowstyle='-|>', lw=1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, 'fig1.png')


# ------------------------------------------------------------- Figure 2
def fig2():
    rows = list(csv.DictReader(open(os.path.join(PE, 'q1_per_ply_predictions.csv'))))
    y = np.array([int(r['true_label']) for r in rows])
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for key, lab, col, ls in (
            ('score_stockfish_all_depths', 'Stockfish', C['sf'], '-'),
            ('score_stockfish_all_depths_plus_maia2', 'Stockfish + Maia-2', C['m2'], '--'),
            ('score_stockfish_all_depths_plus_maia3', 'Stockfish + Maia-3', C['m3'], '-.')):
        s = np.array([float(r[key]) for r in rows])
        f, t, _ = roc_curve(y, s)
        ax.plot(f, t, ls, color=col, label=lab, drawstyle='steps-post')
    ax.axvline(0.01, color=C['grey'], lw=1, ls=':')
    ax.text(0.0108, 0.05, '1% FPR', rotation=90, fontsize=8.5, color=C['grey'])
    ax.set_xlim(0, 0.10)
    ax.set_ylim(0, 1)
    ax.set_xlabel('False-positive rate')
    ax.set_ylabel('True-positive rate')
    ax.grid(alpha=0.25)
    ax.legend(loc='lower right', frameon=False)
    save(fig, 'fig2.png')


# ------------------------------------------------------------- Figure 3
def fig3():
    a = J(PE, 'ablation_aggregates.json')['stacks']
    keys = [('1_irwin', 'Irwin-like'), ('2_irwin+sharp', '+ sharpness'),
            ('2b_sf_all_depths', 'Stockfish\nall depths'),
            ('2c_sf_all+maia2', 'SF + Maia-2'), ('2d_sf_all+maia3', 'SF + Maia-3')]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for i, (k, _l) in enumerate(keys):
        col = C['sf'] if i < 3 else C['m2']
        err(ax, i, a[k], color=col)
        ax.text(i + 0.12, a[k]['point'], '%.3f' % a[k]['point'], fontsize=8.5,
                va='center')
    ax.plot(range(len(keys)), [a[k]['point'] for k, _ in keys], ':',
            color=C['grey'], lw=1)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([l for _, l in keys])
    ax.set_ylabel('AUC (95% player-clustered CI)')
    ax.set_xlim(-0.4, len(keys) - 0.4)
    ax.grid(axis='y', alpha=0.25)
    save(fig, 'fig3.png')


# ------------------------------------------------------------- Figure 4
def fig4():
    a = J(PE, 'post_review', 'r1_architecture_summary.json')
    rows = [('BiLSTM\n(sequence, primary)', a['bilstm_reference']),
            ('Gradient-boosted trees\n(per ply, no context)',
             a['paired_delta']['hist_gradient_boosting']),
            ('MLP\n(per ply, no context)', a['paired_delta']['mlp'])]
    p = os.path.join(R2, 'R2_EXTRA_RESULTS.json')
    if os.path.isfile(p) and 'context' in J(p):
        rows.insert(1, ('Gradient-boosted trees\n(whole-side context)',
                        J(p)['context']['delta']))
    fig, ax = plt.subplots(figsize=(5.4, 0.62 * len(rows) + 0.9))
    for i, (lab, b) in enumerate(rows):
        yy = len(rows) - 1 - i
        ax.errorbar(b['point'], yy, xerr=[[b['point'] - b['ci_lo']],
                                          [b['ci_hi'] - b['point']]],
                    fmt='o', capsize=3, ms=5, color=C['sf'])
    ax.axvline(0, color=C['grey'], lw=1, ls=':')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([l for l, _ in rows][::-1])
    ax.set_xlabel('Paired AUC gain from adding Maia-2 (95% CI)')
    ax.grid(axis='x', alpha=0.25)
    save(fig, 'fig4.png')


# ------------------------------------------------------------- Figure 5
def fig5():
    c = J(PE, 'conjunction_aggregates.json')
    bands = c['bands']
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for fam, col, lab, off in (('maia3', C['m3'], 'Maia-3', 0.06),
                               ('maia2', C['m2'], 'Maia-2', -0.06)):
        pts = [c[fam]['0.1'][b]['lift'] for b in bands]
        x = np.arange(len(bands)) + off
        ax.errorbar(x, [q['point'] for q in pts],
                    yerr=[[q['point'] - q['ci_lo'] for q in pts],
                          [q['ci_hi'] - q['point'] for q in pts]],
                    fmt='o-', capsize=3, ms=5, color=col, label=lab)
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(bands)
    ax.set_xlabel('Player rating band')
    ax.set_ylabel('Lift: injected / clean prevalence')
    ax.legend(frameon=False)
    ax.grid(axis='y', alpha=0.25)
    save(fig, 'fig5.png')


# ------------------------------------------------------------- Figure 6
def fig6():
    d = J(PE, 'post_review', 'r5_dose_response.json')['levels']
    lv = sorted(d)
    x = np.array([d[k]['rate'] * 100 for k in lv])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.9))
    for key, col, lab, ls in (('sf', C['sf'], 'Stockfish', '-'),
                              ('clean', C['m2'], 'Clean stack', '--')):
        b = [d[k][key] for k in lv]
        a1.errorbar(x, [q['point'] for q in b],
                    yerr=[[q['point'] - q['ci_lo'] for q in b],
                          [q['ci_hi'] - q['point'] for q in b]],
                    fmt='o' + ls, capsize=3, ms=4.5, color=col, label=lab)
    a1.set_xlabel('Assisted moves (%)')
    a1.set_ylabel('AUC (95% CI)')
    a1.set_title('AUC by assistance rate')
    a1.legend(frameon=False, loc='lower right')
    a1.grid(alpha=0.25)
    a2.plot(x, [d[k]['tpr_gain_at_fpr1'] for k in lv], 'o-', color=C['sf'])
    a2.set_xlabel('Assisted moves (%)')
    a2.set_ylabel('TPR gain at 1% FPR')
    a2.set_title('Gain at a 1% false-positive budget')
    a2.grid(alpha=0.25)
    fig.tight_layout()
    save(fig, 'fig6.png')


# ------------------------------------------------------------- Figure 7
def fig7():
    t = J(PE, 'q2_transfer_by_band_aggregates.json')['arms']
    bands = ['1000-1300', '1300-1600', '1600-1900', '1900-2200', '2200-2600']
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for arm, col, lab, ls, off in (
            ('real', C['sf'], 'Real-trained', '-', -0.09),
            ('synthetic', C['m2'], 'Synthetic-trained', '--', -0.03),
            ('synthetic_matched', C['m3'], 'Matched-synthetic', '-.', 0.03),
            ('hybrid', C['hyb'], 'Hybrid-trained', ':', 0.09)):
        b = [t[k][arm] for k in bands]
        x = np.arange(len(bands)) + off
        ax.errorbar(x, [q['point'] for q in b],
                    yerr=[[q['point'] - q['ci_lo'] for q in b],
                          [q['ci_hi'] - q['point'] for q in b]],
                    fmt='o' + ls, capsize=2.5, ms=4.5, color=col, label=lab)
    ax.axvline(2.5, color=C['grey'], lw=1, ls=':')
    ax.text(2.55, 0.72, 'generator support\nboundary (1900)', fontsize=8.5,
            color=C['grey'], va='bottom')
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(bands)
    ax.set_xlabel('Rating band')
    ax.set_ylabel('AUC on held-out real fold')
    ax.set_ylim(0.70, 1.0)
    ax.legend(frameon=False, ncol=2, loc='lower left', fontsize=8)
    ax.grid(axis='y', alpha=0.25)
    save(fig, 'fig7.png')


# ------------------------------------------------------------- Figure 8
def fig8():
    f = J(PE, 'post_review', 'r3_attribution_domain_cheat.json')['families']
    rows = [('Stockfish', 'sf'), ('Maia-2', 'maia2'), ('Maia-3', 'maia3'),
            ('Combined clean stack', 'clean')]
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    for i, (lab, k) in enumerate(rows):
        b = f[k]
        yy = len(rows) - 1 - i
        ax.errorbar(b['point'], yy, xerr=[[b['point'] - b['ci_lo']],
                                          [b['ci_hi'] - b['point']]],
                    fmt='o', capsize=3, ms=5, color=C['sf'])
    ax.axvline(0, color=C['grey'], lw=1, ls=':')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([l for l, _ in rows][::-1])
    ax.set_xlabel('DOMAIN AUC minus CHEAT AUC (joint 95% CI)')
    ax.grid(axis='x', alpha=0.25)
    save(fig, 'fig8.png')


# ------------------------------------------------------------- Figure 9
def fig9():
    r = J(PE, 'post_review', 'r4_shortcut_causal.json')['aggregations']
    labs = ['Clean', '+ all Maia-1', '+ Maia-1 without\nthe 26 implicated']
    keys = ['clean', 'clean+maia1_all', 'clean+maia1_nonleaking']
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9))
    for ax, agg, title in ((axs[0], 'example_level', 'Game-side level'),
                           (axs[1], 'move_level', 'Per-ply level')):
        for i, k in enumerate(keys):
            err(ax, i, r[agg][k], color=C['hyb'] if i == 1 else C['sf'])
            ax.text(i + 0.1, r[agg][k]['point'], '%.3f' % r[agg][k]['point'],
                    fontsize=8.5, va='center')
        ax.set_xticks(range(3))
        ax.set_xticklabels(labs, fontsize=8)
        ax.set_xlim(-0.4, 2.6)
        ax.set_title(title)
        ax.set_ylabel('Synthetic-to-real AUC (95% CI)')
        ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    save(fig, 'fig9.png')


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9):
        f()
    json.dump(SIZES, open(os.path.join(OUT, 'sizes.json'), 'w'), indent=1)
    print(SIZES)
