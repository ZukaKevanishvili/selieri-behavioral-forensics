#!/usr/bin/env python3
"""
make_final_results.py — assemble every finished analysis into one
machine-readable results file.

Collects the per-analysis JSON outputs, records which are present and which are
missing rather than quietly emitting a partial file, and stamps provenance so a
number can always be traced back to the run that produced it.
"""

import argparse
import datetime as dt
import json
import os

SOURCES = {
    'q1_q3': 'FINAL_q1q3.json',
    'conjunction': 'FINAL_conjunction.json',
    'robustness': 'FINAL_robustness.json',
    'q2_transfer': 'RESULTS_clean_v2.json',
    'q2_validation_corrected': 'RESULTS_clean_validation.json',
    'q2_attribution': 'FINAL_q2_attribution.json',
    'per_game': 'FINAL_pergame.json',
    'injection_sensitivity': 'FINAL_sensitivity.json',
    'ablation': 'FINAL_ablation.json',
    'transfer_by_band': 'FINAL_transfer_by_band.json',
    'maia3_scale_check': 'FINAL_maia3_scale.json',
    'sanctioned_audit': 'FINAL_sanctioned_audit.json',
    'extraction_provenance': 'PROVENANCE_v2.json',
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', default='../study_data')
    ap.add_argument('--out', default='../study_data/FINAL_RESULTS.json')
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    dd = args.data_dir if os.path.isabs(args.data_dir) \
        else os.path.join(here, args.data_dir)

    out = {
        'generated_utc': dt.datetime.now(dt.timezone.utc)
                           .isoformat(timespec='seconds'),
        'feature_schema': 'v2-sf-maia1-maia2-maia3',
        'primary_feature_stack': 'clean = Stockfish + Maia-2 + Maia-3 '
                                 '(106 columns, zero Maia-1)',
        'inference': 'player-clustered bootstrap; model seeds are a stability '
                     'check and never scientific n',
        'analyses': {}, 'missing': [],
    }

    for key, fname in SOURCES.items():
        p = os.path.join(dd, fname)
        if os.path.isfile(p):
            with open(p, encoding='utf-8') as f:
                out['analyses'][key] = json.load(f)
            out['analyses'][key]['_source_file'] = fname
        else:
            out['missing'].append(fname)

    dest = args.out if os.path.isabs(args.out) else os.path.join(here, args.out)
    with open(dest, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, default=str)

    print('  assembled %d analyses' % len(out['analyses']))
    for k in sorted(out['analyses']):
        print('    + %s' % k)
    if out['missing']:
        print('  MISSING (%d):' % len(out['missing']))
        for m in out['missing']:
            print('    - %s' % m)
    print('  wrote %s' % dest)


if __name__ == '__main__':
    main()
