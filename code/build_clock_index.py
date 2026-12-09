#!/usr/bin/env python3
"""
build_clock_index.py — per-ply remaining-clock sidecar for the real arm.

Clocks are used ONLY to FILTER moves in the time-pressure robustness check.
They are never features. Synthetic clock usage comes from a hand-tuned
think-time model that does not resemble human tempo, so a model given timing
would separate synthetic from real rather than cheat from clean — which is why
Irwin's two timing channels are deliberately absent from the feature set. That
argument bars timing as a predictor; it does not bar using the real arm's own
clocks to ask whether a conclusion survives when time-pressure moves are
dropped.

Writes study_data/clocks_real.json: {site: [seconds_remaining_per_ply]}.
"""

import glob
import json
import os
import re

import chess.pgn

CLK = re.compile(r'\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]')


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, '..', 'study_data')
    idx, n_games, n_plies, missing = {}, 0, 0, 0

    for path in sorted(glob.glob(os.path.join(out_dir, 'real_*_games.pgn'))
                       + glob.glob(os.path.join(out_dir, 'validation_*.pgn'))):
        with open(path, encoding='utf-8') as f:
            while True:
                g = chess.pgn.read_game(f)
                if g is None:
                    break
                site = g.headers.get('Site', '')
                secs = []
                node = g
                while node.variations:
                    node = node.variation(0)
                    m = CLK.search(node.comment or '')
                    if m:
                        h, mi, s = m.groups()
                        secs.append(int(h) * 3600 + int(mi) * 60 + float(s))
                    else:
                        secs.append(None)
                        missing += 1
                if site and secs:
                    idx[site] = secs
                    n_games += 1
                    n_plies += len(secs)

    p = os.path.join(out_dir, 'clocks_real.json')
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(idx, f)
    print('  %d games, %d plies indexed (%d plies had no clock)'
          % (n_games, n_plies, missing))
    have = [s for v in idx.values() for s in v if s is not None]
    if have:
        import numpy as np
        q = np.percentile(have, [1, 5, 10, 25, 50])
        print('  remaining-clock percentiles (s): '
              '1%%=%.0f 5%%=%.0f 10%%=%.0f 25%%=%.0f 50%%=%.0f' % tuple(q))
        print('  plies under 30s: %d (%.2f%%)'
              % (sum(1 for s in have if s < 30),
                 100 * sum(1 for s in have if s < 30) / len(have)))
    print('  wrote %s' % p)


if __name__ == '__main__':
    main()
