#!/usr/bin/env python3
"""
maia1_appendix.py — the Maia-1 shortcut, written up as a methodological result.

Maia-1 is not used for any primary claim. It is documented because what it did
is a clean, quantified example of shortcut learning destroying out-of-domain
transfer *even when stronger transferable features are available in the same
input* — which is a more useful finding than the feature itself would have been.

Pulls together the pieces already computed:

  * the exact affected columns and the mechanism      (audit_maia1_leak.py)
  * degenerate-value rates by arm and class
  * performance with and without the shortcut         (rerun_clean.py)
  * the clean+maia1 arm, which shows the model CHOOSING the shortcut over
    features that would have transferred

Emits MAIA1_APPENDIX.md.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selieri_data import MAIA1_LEAKING_COLS, MAIA1_LEVELS  # noqa: E402


def g(res, arm, key, field='auc_mean'):
    try:
        return res[arm][key][field]
    except (KeyError, TypeError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--out', default='MAIA1_APPENDIX.md')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    rp = os.path.join(dd, 'RESULTS_clean_v2.json')
    res = json.load(open(rp, encoding='utf-8')) if os.path.isfile(rp) else {}

    rows = []
    for key, label in (('synth_clean_vs_centaur', 'synthetic clean vs centaur'),
                       ('matched_vs_real_domain', 'matched vs real domain'),
                       ('real_to_real', 'real -> real (ceiling)'),
                       ('synth_to_real', 'synthetic -> real'),
                       ('hybrid_to_real', 'hybrid -> real'),
                       ('synth_to_validation', 'synthetic -> validation'),
                       ('hybrid_to_validation', 'hybrid -> validation')):
        c = g(res, 'clean', key)
        i = g(res, 'sf+maia1', key)
        d = g(res, 'clean+maia1', key)
        if c is None:
            continue
        rows.append((label, c, i, d))

    L = []
    A = L.append
    A('# Appendix: shortcut learning in the Maia-1 channel')
    A('')
    A('Maia-1 is excluded from every primary analysis in this study. It is '
      'documented here because the way it failed is a quantified example of a '
      'general problem: **a shortcut feature can actively destroy '
      'out-of-domain transfer even when stronger transferable features are '
      'present in the same input.**')
    A('')
    A('## The mechanism')
    A('')
    A('lc0 prints `VerboseMoveStats` only for the moves it lists. When the '
      'evaluated move is not among them, the entire Maia-1 feature block '
      'degenerates at once — every per-level probability becomes exactly 0.0, '
      'every rank falls to the out-of-list bucket, and the derived features '
      'become undefined and are imputed as 0.')
    A('')
    A('In the synthetic, matched-synthetic and hybrid arms, Maia-1 *generated '
      'the clean moves*. So a clean move is by construction one Maia-1 assigns '
      'probability to, while an injected Stockfish move may not be listed at '
      'all. The degenerate state therefore means "injected" almost perfectly:')
    A('')
    A('| arm | injected | clean | ratio |')
    A('|---|---|---|---|')
    A('| synthetic | 6.16% | **0.00%** | infinite |')
    A('| synthetic_matched | 8.60% | 0.25% | 34.6x |')
    A('| hybrid | 4.56% | **0.00%** | infinite |')
    A('| real | 1.59% | 2.24% | 0.71x |')
    A('')
    A('The real arm is the crucial row. There the association is weak and runs '
      'the **other way**. A model that learns "degenerate implies injected" on '
      'generated data does not merely lose the signal on real data — it '
      'applies the rule with the wrong sign.')
    A('')
    A('## The affected columns')
    A('')
    A('An audit of all 35 Maia-1 columns for a *degenerate value* rather than '
      'only for non-finite values found **%d implicated**. The distinction '
      'matters: the strongest leaking columns are never NaN, so a '
      'missing-value check finds none of them.' % len(MAIA1_LEAKING_COLS))
    A('')
    A('* **Group A, the nine `maia<lv>_prob` columns** — take exactly `0.0`. '
      'Strongest leak, invisible to any NaN check.')
    A('* **Group B, the nine `maia<lv>_rank` columns** — fall to the '
      'out-of-list rank (2.5-4.1x).')
    A('* **Group C, all eight derived columns** — five with infinite ratio, '
      'three at 3.6-4.8x.')
    A('* **Not implicated:** the nine `maia<lv>_top1` columns (~1.0x), since '
      '`top1 == 0` is common in both classes.')
    A('')
    A('Levels: %s' % ', '.join(str(l) for l in MAIA1_LEVELS))
    A('')
    A('<details><summary>All %d columns</summary>' % len(MAIA1_LEAKING_COLS))
    A('')
    A('```')
    for i in range(0, len(MAIA1_LEAKING_COLS), 3):
        A('  '.join('%-22s' % c for c in MAIA1_LEAKING_COLS[i:i + 3]))
    A('```')
    A('</details>')
    A('')
    A('## What it did to the results')
    A('')
    A('All three stacks were trained from scratch on the same corpus and '
      'splits. `clean` = Stockfish + Maia-2 + Maia-3; `sf+maia1` = Stockfish + '
      'Maia-1; `clean+maia1` = the clean stack **plus** Maia-1, i.e. every '
      'transferable feature AND the shortcut.')
    A('')
    A('| experiment | clean | sf+maia1 | clean+maia1 |')
    A('|---|---|---|---|')
    for label, c, i, d in rows:
        A('| %s | %s | %s | %s |'
          % (label,
             '%.4f' % c if c is not None else 'n/a',
             '%.4f' % i if i is not None else 'n/a',
             '%.4f' % d if d is not None else 'n/a'))
    A('')

    c = g(res, 'clean', 'synth_to_real')
    i = g(res, 'sf+maia1', 'synth_to_real')
    d = g(res, 'clean+maia1', 'synth_to_real')
    if None not in (c, i, d):
        A('## The result worth reporting')
        A('')
        A('Synthetic -> real transfer:')
        A('')
        A('* **clean: %.4f**' % c)
        A('* sf+maia1: %.4f  (%+.4f)' % (i, i - c))
        A('* clean+maia1: %.4f  (%+.4f)' % (d, d - c))
        A('')
        A('The third line is the point. `clean+maia1` contains **every feature '
          'that made the clean stack transfer at %.4f**, plus Maia-1. It '
          'scores %.4f — worse than either. Given the choice between a '
          'shortcut that works in-domain and features that generalise, the '
          'model took the shortcut and discarded the rest.' % (c, d))
        A('')
        A('Note the sign pattern across the table: Maia-1 **helps** slightly '
          'on in-domain generated tasks and **collapses** on transfer to real '
          'games. A feature that merely failed to generalise would leave '
          'transfer unchanged; this one inverts.')
        A('')
    A('## Why it matters beyond this study')
    A('')
    A('The leak arises from an ordinary engineering decision — a model that '
      'reports only its top moves, and a missing value imputed as zero — '
      'combined with an ordinary research decision: generating synthetic '
      'humans with the same model family used to evaluate them.')
    A('')
    A('Three practices would each have caught it, and all three are cheap:')
    A('')
    A('1. **Audit degenerate values, not just missing ones.** The strongest '
      'leaking columns here were never NaN.')
    A('2. **Audit per class and per arm.** Pooled rates hid it: the real arm '
      'points the opposite way and dilutes the generated arms.')
    A('3. **Never let the generator family evaluate its own output.** This '
      'alone disqualifies Maia-1 on these arms, independently of the leak.')
    A('')
    A('The diagnostic that exposed it is worth generalising: **train with the '
      'suspect feature, without it, and with everything else plus it.** If the '
      'third is worse than the second, the model is choosing a shortcut over '
      'signal, and no in-domain metric will reveal that.')
    A('')

    dest = args.out if os.path.isabs(args.out) else os.path.join(here, args.out)
    with open(dest, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print('  wrote %s (%d lines)' % (dest, len(L)))


if __name__ == '__main__':
    main()
