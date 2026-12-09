#!/usr/bin/env python3
"""
extract_features.py — feature extraction for the rating-stratified study.

Two changes from the pilot extractor:

1. Maia is run at **nodes=1** and read from its policy head, across the whole
   maia-1100..1900 ladder. Maia's human-likeness is a property of the raw policy
   (McIlroy-Young et al., KDD 2020); the pilot drove it with time-limited MCTS
   (0.08 / 0.15 / 0.30 s), which makes it play stronger and less human, and which
   is why its D10 and D15 tiers came out identical on 99.98%+ of moves.

2. The ladder yields a per-move **move rating** — the rating band whose human
   model finds the move most natural — and hence `maia_rating_gap`, the gap
   between how strong the move looks and how strong the player actually is.
   That is the rating-relative signal the study is built on: a 2400's moves
   should look ~2400, and engine-assisted moves should look far stronger than
   the player who played them.

Scores the move named in `eval_uci` (from inject_cheat.py) in the real position,
while advancing the board by the real game move.

Usage
-----
  python extract_features.py --pgn ../study_data/study_games.pgn \
      --labels ../study_data/study_labels.jsonl \
      --out ../study_data/study_features.jsonl
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

import chess
import chess.engine
import chess.pgn
import numpy as np

# Torch must be told how many threads it may use BEFORE any model is built.
# Left unconstrained it claims every core and fights Stockfish and the nine lc0
# processes for them: the Maia-3 channel measured 77 ms/ply (5 s/game) in
# isolation but inflated a whole extraction to 318 s/game purely through
# contention. One thread per worker keeps the cost where the benchmark says it
# should be, since several extraction workers run in parallel anyway.
try:
    import torch
    torch.set_num_threads(int(os.environ.get('SELIERI_TORCH_THREADS', '1')))
except Exception:
    pass

# Feature schema version. v1 = Stockfish + Maia-1 + Maia-2 + Ease.
# v2 adds the Maia-3 channel. Outputs are written to separate files per schema
# so a v1 extraction is never silently mixed with a v2 one.
FEATURE_SCHEMA = 'v2-sf-maia1-maia2-maia3'

SF_DEPTHS = [10, 15, 20]

# MultiPV 4 rather than 6. Profiling the extractor on real positions showed
# Stockfish at depth 20 is 75% of the whole run (2.542 s/ply of 3.388), while
# the nine-net Maia-1 ladder — the obvious thing to cut — is 2.0%. Narrowing
# depth-20 MultiPV from 6 to 4 removes 29% of total runtime.
#
# What it costs: MULTIPV bounds only `Rank` (capped at MULTIPV+1) and
# `Ambiguity05` (moves within 0.05 winning-chance of best). Irwin itself caps
# rank at 15 and its ambiguity saturates at 5, so six heads was already
# generous; four coarsens the tail of the rank distribution and nothing else.
MULTIPV = 4
MAIA_LEVELS = [1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900]
METRICS = ['Rank', 'CPL', 'AdvWP', 'BestWP', 'WCL',
           'Ambiguity05', 'difNextBest', 'difNextWorst', 'Sharpness',
           # Irwin tensor channel 10: np.average(PVsWinningChancesLoss()), the
           # mean of (best_wp - wp_i) over the MultiPV heads. Measures how fast
           # quality falls off across candidate moves.
           'AvgWCL']

# Irwin tensor channel 9 is WCL minus the GAME's mean WCL, so it needs the whole
# game before it can be computed; it is filled in a second pass per depth.
DERIVED_METRICS = ['WCLdev']

# ---------------------------------------------------------------- SF helpers
# Definitions preserved verbatim from feature_extractor.py so the new features
# remain directly comparable with the pilot's.


def logistic_wp_from_cp(cp):
    if cp is None:
        return None
    return 1.0 / (1.0 + math.exp(-0.004 * cp))


def wdl_counts_for_pov(wdl_obj, turn_is_white):
    if wdl_obj is None:
        return None
    if hasattr(wdl_obj, 'pov'):
        try:
            w = wdl_obj.pov(chess.WHITE if turn_is_white else chess.BLACK)
            return (int(w.wins), int(w.draws), int(w.losses))
        except Exception:
            pass
    if isinstance(wdl_obj, (list, tuple)) and len(wdl_obj) == 3:
        return tuple(int(x) for x in wdl_obj)
    return None


def wp_from_wdl_pov(wdl_obj, turn_is_white):
    c = wdl_counts_for_pov(wdl_obj, turn_is_white)
    if not c:
        return None
    W, D, L = c
    tot = W + D + L
    return (W + 0.5 * D) / float(tot) if tot > 0 else None


# lc0's WDL-rescale sharpness is s = 2 / (a + b) with a = log(1/l - 1),
# b = log(1/w - 1) — structurally what the pilot implemented. But lc0 also caps
# it (the hidden --wdl-max-s option, described as a safeguard "against
# unrealistically broad WDL distributions coming from the neural network") and
# the pilot did not.
#
# The singularity is at D -> 0: a + b -> 0 exactly when logit(W) = -logit(L),
# i.e. when the draw probability vanishes. Stockfish's WDL model rarely emits
# D = 0 so its sharpness stayed under 0.76 in the pilot data, but LC0 does emit
# it constantly, and LC0_D20_Sharpness reached **5.07e+26** with a mean of
# 1.05e+22 and 12.4% of values above 100. After StandardScaler that column is a
# near-constant plus a few enormous spikes, i.e. a dead-to-harmful feature —
# one of the nine LC0 features wasted, which is part of why LC0 contributed so
# little.
WDL_MAX_S = 4.0          # cap on s before squaring -> sharpness <= 16
MIN_DRAW_PROB = 1e-3     # keep D away from the singularity


def sharpness_from_wdl_counts(c, max_s=WDL_MAX_S):
    if not c:
        return None
    tot = float(sum(c)) or 1.0
    w, d, l = (float(c[0]) / tot, float(c[1]) / tot, float(c[2]) / tot)
    # push a vanishing draw mass back above the singularity, renormalising
    if d < MIN_DRAW_PROB:
        scale = (1.0 - MIN_DRAW_PROB) / max(w + l, 1e-12)
        w, l, d = w * scale, l * scale, MIN_DRAW_PROB
    W = min(max(w, 1e-4), 0.9999)
    L = min(max(l, 1e-4), 0.9999)
    denom = math.log((1.0 / W) - 1.0) + math.log((1.0 / L) - 1.0)
    if not np.isfinite(denom) or denom <= 0.0:
        return float(max_s ** 2)
    s = min(2.0 / denom, max_s)
    return float(max(s, 0.0) ** 2)


def ease(cands, alpha=1.0 / 3.0, beta=1.5):
    """matstc's "Ease (for Humans)" metric, 0 = treacherous, 1 = straightforward.

    cands: list of (policy_prob_0_to_1, q) for each candidate move, where q is
    that move's evaluation on [-1, +1] from the mover's point of view.

    NOTE: the equation in the original post is published as an image, so this is
    a reconstruction from the stated semantics — P_i policy values, Q_i and
    Qmax evaluations, alpha = 1/3 "bias to give more resolution at the top end",
    beta = 1.5 "emphasis on high-probability moves", forced move -> 1. It
    reproduces every property the author states, but verify against the post's
    Colab notebook before quoting numbers in the paper.

    The adaptation here takes P_i from Maia's policy head and Q_i from
    Stockfish's MultiPV, so the metric explicitly contrasts *what a human is
    likely to play* against *what is objectively good* — the conjunction this
    study is about.
    """
    cands = [(p, q) for p, q in cands if p is not None and q is not None]
    if not cands:
        return float('nan')
    qmax = max(q for _, q in cands)
    wsum = 0.0
    acc = 0.0
    for p, q in cands:
        w = max(p, 0.0) ** beta
        # quality of this move relative to the best, on [0, 1]
        rel = 1.0 - (qmax - q) / 2.0
        acc += w * min(max(rel, 0.0), 1.0)
        wsum += w
    if wsum <= 0:
        return float('nan')
    return float((acc / wsum) ** alpha)


def ambiguity_count(wps, best_wp, eps=0.05):
    return sum(1 for wp in wps
               if wp is not None and best_wp is not None and abs(wp - best_wp) < eps)


def dif_next_best(wps, idx):
    if idx is None or idx == 0:
        return 0.0
    b, h = wps[idx - 1], wps[idx]
    return 0.0 if (b is None or h is None) else b - h


def dif_next_worst(wps, idx):
    if idx is None or idx >= len(wps) - 1:
        return 0.0
    w, h = wps[idx + 1], wps[idx]
    return 0.0 if (w is None or h is None) else w - h


def wcl_val(best_wp, adv_wp):
    if best_wp is None or adv_wp is None:
        return None
    return max(0.0, best_wp - adv_wp)


# ------------------------------------------------------------- Maia ladder
class MaiaLadder:
    """One lc0 process per rating level, read at nodes=1 from the policy head."""

    P_RE = re.compile(r'^info string\s+(\S+)\s+.*?\(P:\s*([0-9.]+)%\)')
    # At nodes=1 no child is evaluated, so every child reports the root's Q.
    # That gives a position evaluation from the side-to-move's point of view for
    # free, out of the same call that produces the policy — which is what lets
    # the generators resign like humans do instead of grinding every game to
    # mate. Self-play that never resigns runs ~35% longer than real games, and
    # game length alone would then betray synthetic provenance.
    Q_RE = re.compile(r'\(Q:\s*(-?[0-9.]+)\)')

    def __init__(self, lc0_path, weights_dir, levels=MAIA_LEVELS, backend='blas'):
        self.levels = list(levels)
        self.procs = {}
        cwd = os.path.dirname(os.path.abspath(lc0_path))
        for lv in self.levels:
            w = os.path.join(weights_dir, f'maia-{lv}.pb.gz')
            if not os.path.isfile(w):
                raise SystemExit(f'missing Maia weights: {w}')
            p = subprocess.Popen([lc0_path], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 text=True, bufsize=1, cwd=cwd)
            self._send(p, 'uci')
            self._wait(p, 'uciok')
            self._send(p, f'setoption name WeightsFile value {w}')
            self._send(p, 'setoption name VerboseMoveStats value true')
            self._send(p, f'setoption name Backend value {backend}')
            self._send(p, 'isready')
            self._wait(p, 'readyok')
            self.procs[lv] = p

    @staticmethod
    def _send(p, cmd):
        p.stdin.write(cmd + '\n')
        p.stdin.flush()

    @staticmethod
    def _wait(p, tok, cap=4000):
        out = []
        for _ in range(cap):
            line = p.stdout.readline()
            if not line:
                break
            out.append(line.rstrip('\n'))
            if line.startswith(tok):
                break
        return out

    def policy(self, fen):
        """-> {level: {uci: probability}} for the given position.

        Also records the root evaluation per level in `self.last_q`, from the
        side-to-move's point of view (-1 lost .. +1 won).
        """
        res = {}
        self.last_q = {}
        for lv, p in self.procs.items():
            self._send(p, f'position fen {fen}')
            self._send(p, 'go nodes 1')
            lines = self._wait(p, 'bestmove')
            pol = {}
            qs = []
            for l in lines:
                m = self.P_RE.match(l)
                if m:
                    pol[m.group(1)] = float(m.group(2)) / 100.0
                mq = self.Q_RE.search(l)
                if mq:
                    qs.append(float(mq.group(1)))
            res[lv] = pol
            self.last_q[lv] = qs[0] if qs else None
        return res

    def close(self):
        for p in self.procs.values():
            try:
                self._send(p, 'quit')
                p.wait(timeout=5)
            except Exception:
                p.kill()


# Maia-2 rating bins (maia2.utils.create_elo_dict): 100-point resolution from
# 1100 to 1999, then a single ">=2000" bucket. Probe points are chosen to land
# one per bin.
MAIA2_PROBES = [1050, 1150, 1250, 1350, 1450, 1550, 1650, 1750, 1850, 1950, 2050]


class Maia2Ladder:
    """Maia-2 (NeurIPS 2024) as a rating-conditioned human model.

    Maia-1 needs nine separate networks to cover nine strengths; Maia-2 is a
    single model that takes the rating as an input, so the same profile sweep
    costs one model load instead of nine lc0 processes, and runs about two
    orders of magnitude faster per position.

    IMPORTANT CEILING: the rating conditioning saturates at 2000 — every rating
    from 2000 upward maps to the same ">=2000" bucket, so 2200, 2400 and 2600
    are indistinguishable to the model. Maia-2 therefore does NOT rescue an
    absolute rating-gap feature for the high band; if anything its ceiling is
    lower than the Maia-1 ladder's top level of 1900. The scale-free profile
    shape (slope / monotonicity) remains the usable signal above 2000, and the
    ceiling itself is worth reporting: both Maia generations saturate below the
    rating range where anti-cheat false positives matter most.
    """

    def __init__(self, model_type='rapid', device='cpu', probes=MAIA2_PROBES):
        from maia2 import model as _m, inference as _inf
        self._inf = _inf
        self.model = _m.from_pretrained(type=model_type, device=device)
        self.prepared = _inf.prepare()
        self.probes = list(probes)

    def policy(self, fen, elo_oppo=None):
        """-> {probe_rating: {uci: probability}}"""
        out = {}
        for r in self.probes:
            opp = elo_oppo if elo_oppo is not None else r
            try:
                probs, _score = self._inf.inference_each(
                    self.model, self.prepared, fen, r, opp)
            except Exception:
                probs = {}
            out[r] = probs
        return out

    def close(self):
        pass




# Maia-3 probe grid. Unlike Maia-1 (hard ceiling 1900) and Maia-2 (everything
# >=2000 collapses into one bucket), Maia-3 conditioning stays active across the
# whole corpus range: measured total-variation distance from a 1200 reference
# was 0.127 over 1500-1900 and 0.312 over 2200-2600, still rising at 2600, with
# the top move changing in half the probed positions. It is therefore the only
# available model that can represent the 2200-2600 band the study's central
# claim rests on.
MAIA3_PROBES = [1100, 1300, 1500, 1700, 1900, 2100, 2300, 2500]
MAIA3_MODEL = 'maia3-5m'


class Maia3Ladder:
    """Maia-3 (Chessformer) as a rating-conditioned human model.

    Driven through Maia3UCIEngine.score_moves() rather than the UCI text
    interface. That matters: the stdio interface emits only cp/wdl from the
    value head, so policy probabilities are unreachable over it and a UCI-based
    channel would carry ranks alone. score_moves() returns the masked softmax
    over legal moves, which is the same feature shape taken from lc0 for Maia-1.
    """

    def __init__(self, model=MAIA3_MODEL, probes=MAIA3_PROBES, multipv=20):
        import maia3.uci as U
        cfg = U.parse_args(['--model', model])
        self.eng = U.Maia3UCIEngine(cfg)
        self.eng.multipv = multipv
        self.eng.ensure_model_loaded()
        self.probes = list(probes)
        self.model = model

    def policy(self, board, elo_oppo=None):
        """-> {probe_rating: {uci: probability}} for the given board.

        One batched forward pass covers every probe. Going through
        score_moves() instead cost 688 s/game — it re-runs the model on each
        candidate move to attach value-head WDL that these features never use.
        """
        import torch
        from maia3.dataset import get_legal_moves_mask

        eng = self.eng
        eng.board = board.copy()
        eng._reset_history()

        tokens = eng._tokens_from_history(eng.history).unsqueeze(0)
        legal_mask = get_legal_moves_mask(board, eng.all_moves_dict)
        if not bool(legal_mask.any()):
            return {r: {} for r in self.probes}

        n = len(self.probes)
        dev = eng.cfg.device
        tok = tokens.repeat(n, *([1] * (tokens.dim() - 1))).to(dev)
        self_e = torch.tensor(self.probes, dtype=torch.long, device=dev)
        oppo_e = torch.tensor(
            [elo_oppo if elo_oppo is not None else r for r in self.probes],
            dtype=torch.long, device=dev)

        with torch.no_grad():
            logits_move, _v, _ = eng.model(tok, self_e, oppo_e)

        mask = legal_mask.to(dev)
        logits = logits_move.float().masked_fill(~mask.unsqueeze(0), float('-inf'))
        probs = torch.softmax(logits, dim=-1)

        # only the legal indices can carry mass, so map those once
        legal_idx = torch.nonzero(mask, as_tuple=False).flatten().tolist()
        uci_by_idx = {}
        for i in legal_idx:
            mv = eng._move_from_index(i)
            if mv is not None:
                uci_by_idx[i] = mv.uci() if hasattr(mv, 'uci') else str(mv)

        out = {}
        for row, r in enumerate(self.probes):
            pr = probs[row]
            out[r] = {u: float(pr[i]) for i, u in uci_by_idx.items()}
        return out

    def close(self):
        pass


# ------------------------------------------------------------- SF features
def sf_features(engine, board, eval_move, depth):
    turn_white = board.turn == chess.WHITE
    try:
        infos = engine.analyse(board, chess.engine.Limit(depth=depth), multipv=MULTIPV)
    except Exception:
        return {m: None for m in METRICS}, []
    infos = [infos] if isinstance(infos, dict) else infos

    pairs = []
    for info in infos:
        pv = info.get('pv') or []
        if not pv:
            continue
        try:
            cp = info['score'].pov(board.turn).score(mate_score=100000)
        except Exception:
            cp = None
        pairs.append((pv[0], cp, info))

    wps = []
    for _mv, cp, info in pairs:
        wps.append(wp_from_wdl_pov(info.get('wdl'), turn_white)
                   or logistic_wp_from_cp(cp))

    best_wp = wps[0] if wps else None
    best_cp = pairs[0][1] if pairs else None

    rank, played_idx, adv_cp, adv_wp = MULTIPV + 1, None, None, None
    if pairs:
        seq = [mv for mv, _, _ in pairs]
        if eval_move in seq:
            played_idx = seq.index(eval_move)
            rank = played_idx + 1
            adv_cp = pairs[played_idx][1]
            adv_wp = wps[played_idx]

    if adv_cp is None:
        # The eval move fell outside the MultiPV heads: evaluate it directly.
        # After pushing it the score is reported from the opponent's point of
        # view, so negate the cp and read the WDL from the mover's colour.
        try:
            b2 = board.copy()
            b2.push(eval_move)
            i2 = engine.analyse(b2, chess.engine.Limit(depth=max(4, depth - 4)))
            adv_cp = -i2['score'].pov(b2.turn).score(mate_score=100000)
            adv_wp = wp_from_wdl_pov(i2.get('wdl'), turn_white) \
                or logistic_wp_from_cp(adv_cp)
        except Exception:
            pass

    sharp = None
    if pairs:
        sharp = sharpness_from_wdl_counts(
            wdl_counts_for_pov(pairs[0][2].get('wdl'), turn_white))

    feats = {
        'Rank': rank,
        'CPL': abs(best_cp - adv_cp) if (best_cp is not None and adv_cp is not None) else None,
        'AdvWP': adv_wp,
        'BestWP': best_wp,
        'WCL': wcl_val(best_wp, adv_wp),
        'Ambiguity05': ambiguity_count(wps, best_wp) if wps else None,
        'difNextBest': dif_next_best(wps, played_idx),
        'difNextWorst': dif_next_worst(wps, played_idx),
        'Sharpness': sharp,
        # Irwin: [best_wp - wp_i for each PV head], averaged. Deliberately not
        # clamped at 0, matching PVsWinningChancesLoss().
        'AvgWCL': (float(np.mean([best_wp - wp for wp in wps if wp is not None]))
                   if (wps and best_wp is not None) else None),
    }
    # candidate list for Ease: (uci, q) with q on [-1, +1] from the mover's POV
    cands = [(mv.uci(), 2.0 * wp - 1.0)
             for (mv, _cp, _i), wp in zip(pairs, wps) if wp is not None]
    return feats, cands


# ----------------------------------------------------------- Maia features
def maia_features(pol_by_level, eval_uci, player_elo, levels=None, prefix='maia'):
    """Per-level rank/prob/top1 plus the derived rating-relative signals.

    Shared by both human models: Maia-1 (nine lc0 nets, `prefix='maia'`) and
    Maia-2 (one rating-conditioned model probed per bin, `prefix='maia2'`), so
    the two generations produce directly comparable feature blocks.
    """
    levels = list(MAIA_LEVELS if levels is None else levels)
    # Per-level names concatenate prefix and level ('maia1100_rank'), but the
    # Maia-3 grid needs a separator to stay readable ('maia3_1100_rank'), so its
    # prefix carries a trailing underscore. The derived names must not inherit
    # it: '{prefix}_move_rating' would emit 'maia3__move_rating' while the
    # accumulator registers 'maia3_move_rating', leaving the registered column
    # permanently empty and the real values in a column nothing reads.
    base = prefix.rstrip('_')
    out = {}
    probs = {}
    for lv in levels:
        pol = pol_by_level.get(lv, {})
        p = pol.get(eval_uci, 0.0)
        probs[lv] = p
        order = sorted(pol.items(), key=lambda kv: -kv[1])
        rank = next((i + 1 for i, (u, _) in enumerate(order) if u == eval_uci), len(order) + 1)
        out[f'{prefix}{lv}_rank'] = rank
        out[f'{prefix}{lv}_prob'] = p
        out[f'{prefix}{lv}_top1'] = 1 if (order and order[0][0] == eval_uci) else 0

    tot = sum(probs.values())
    lv_arr = np.array(levels, dtype=float)
    p_arr = np.array([probs[lv] for lv in levels], dtype=float)
    lo, hi = levels[0], levels[-1]

    if tot > 0:
        move_rating = float((lv_arr * p_arr).sum() / tot)
        q = p_arr / tot
        ent = float(-(q * np.log(q + 1e-12)).sum())
    else:
        move_rating = float('nan')
        ent = float('nan')

    out[f'{base}_move_rating'] = move_rating
    out[f'{base}_argmax_level'] = float(max(probs, key=probs.get)) if tot > 0 else float('nan')
    out[f'{base}_max_prob'] = float(p_arr.max()) if p_arr.size else 0.0
    out[f'{base}_entropy'] = ent

    # --- scale-free profile shape -------------------------------------------
    # maia_move_rating is a weighted mean over a ladder that stops at 1900, so
    # it cannot exceed 1900 and a raw (move_rating - player_elo) gap is
    # dominated by that ceiling for any player above ~1900: in a smoke test on
    # 2200-2400 games it read about -720 for cheat and clean alike, i.e. it
    # measured the ceiling and not the move.
    #
    # What survives the ceiling is the SHAPE of the profile across the ladder.
    # A move a strong human would choose gets steadily more probable as the
    # reference model's rating rises; an engine move is no more attractive to
    # maia-1900 than to maia-1100. In the same smoke test this separated the
    # classes in the predicted direction (clean +0.121, injected -0.003) where
    # the absolute gap did not.
    out[f'{base}_prob_slope'] = float(probs[hi] - probs[lo])
    if tot > 0 and p_arr.std() > 1e-12:
        # correlation of policy mass with ladder rating: +1 = strictly more
        # human-like the stronger the reference model, -1 = the reverse
        lz = (lv_arr - lv_arr.mean()) / lv_arr.std()
        pz = (p_arr - p_arr.mean()) / p_arr.std()
        out[f'{base}_monotonicity'] = float((lz * pz).mean())
        # normalised slope, insensitive to the move's overall popularity
        out[f'{base}_slope_norm'] = float((probs[hi] - probs[lo]) / (p_arr.max() + 1e-9))
    else:
        out[f'{base}_monotonicity'] = float('nan')
        out[f'{base}_slope_norm'] = float('nan')

    # Kept for reference and for players inside the ladder's range, but it is
    # ceiling-bound above 1900 — do not use it as the headline feature.
    out[f'{base}_rating_gap'] = (move_rating - player_elo) \
        if (player_elo and tot > 0) else float('nan')
    return out


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pgn', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stockfish', default='../stockfish/stockfish.exe')
    ap.add_argument('--lc0', default='../Lc0/lc0.exe')
    ap.add_argument('--maia-dir', default='../maia_weights')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--hash', type=int, default=256)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--resume', action='store_true',
                    help='skip games already present in --out')
    ap.add_argument('--maia1', dest='maia1', action='store_true', default=True,
                    help='Maia-1 ladder via lc0 at nodes=1 (default on)')
    ap.add_argument('--no-maia1', dest='maia1', action='store_false')
    ap.add_argument('--maia2', dest='maia2', action='store_true', default=True,
                    help='Maia-2 rating-conditioned channel (default on)')
    ap.add_argument('--no-maia2', dest='maia2', action='store_false')
    ap.add_argument('--maia2-type', default='rapid', choices=['rapid', 'blitz'])
    ap.add_argument('--maia3', dest='maia3', action='store_true', default=True,
                    help='Maia-3 rating-conditioned channel (default on)')
    ap.add_argument('--no-maia3', dest='maia3', action='store_false')
    ap.add_argument('--maia3-model', default=MAIA3_MODEL)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    rel = lambda p: p if os.path.isabs(p) else os.path.join(here, p)
    sf_path, lc0_path, maia_dir = rel(args.stockfish), rel(args.lc0), rel(args.maia_dir)

    labels = {}
    with open(args.labels, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            labels[r['game_id']] = r

    done = set()
    if args.resume and os.path.isfile(args.out):
        with open(args.out, encoding='utf-8') as f:
            for line in f:
                try:
                    done.add(json.loads(line)['game_id'])
                except Exception:
                    pass
        print(f'  resuming: {len(done)} games already extracted')

    print(f'[extract_features] SF depths={SF_DEPTHS} multipv={MULTIPV}  '
          f'Maia ladder={MAIA_LEVELS} @ nodes=1')
    sf = chess.engine.SimpleEngine.popen_uci(sf_path)
    sf.configure({'Threads': args.threads, 'Hash': args.hash, 'UCI_ShowWDL': True})
    ladder = MaiaLadder(lc0_path, maia_dir) if args.maia1 else None
    ladder2 = Maia2Ladder(model_type=args.maia2_type) if args.maia2 else None
    if ladder2:
        print(f'  Maia-2 ({args.maia2_type}) probes: {MAIA2_PROBES}')
    ladder3 = Maia3Ladder(model=args.maia3_model) if args.maia3 else None
    if ladder3:
        print(f'  Maia-3 ({args.maia3_model}) probes: {MAIA3_PROBES}')

    n_done = 0
    t0 = time.time()
    mode = 'a' if (args.resume and os.path.isfile(args.out)) else 'w'
    try:
        with open(args.pgn, encoding='utf-8') as fin, \
             open(args.out, mode, encoding='utf-8') as fout:
            gid = -1
            while True:
                game = chess.pgn.read_game(fin)
                if game is None:
                    break
                gid += 1
                if gid not in labels or gid in done:
                    continue
                if args.limit and n_done >= args.limit:
                    break
                meta = labels[gid]
                moves = list(game.mainline_moves())
                if len(moves) != meta['moves_count']:
                    print(f'  skip g{gid}: ply mismatch')
                    continue

                # NOTE ON TIMING (Irwin channels 4 and 5, emt/timeAvg and
                # |emt-timeAvg|/timeAvg): deliberately NOT extracted.
                #
                # PRIMARY REASON — domain leakage. The corpus mixes real Lichess
                # games with synthetic ones, and synthetic clock usage comes from
                # data_generator.py's hand-tuned human_think_time(), which does
                # not resemble real human tempo. A model given timing would learn
                # "synthetic vs real" rather than "cheat vs clean", and to the
                # extent the label correlates with the source it would score well
                # for entirely the wrong reason. Timing is the single largest
                # giveaway of synthetic provenance, so it is dropped outright.
                #
                # SECONDARY — within the real-game arm timing is uninformative
                # anyway: the matched counterfactual design leaves the clocks
                # untouched by injection, so a cheat game and its clean
                # counterpart carry identical timing.
                #
                # Consequence for the paper: the Irwin baseline here is 8 of
                # Irwin's 10 channels, and no claim may be made about beating
                # full Irwin, which draws two of ten channels from timing.
                #
                # The same logic applies to ANY feature that separates synthetic
                # from real provenance — see the domain-separability check noted
                # in the evaluation plan.
                acc = {f'SF_D{d}_{m}': [] for d in SF_DEPTHS for m in METRICS}
                if args.maia1:
                    for lv in MAIA_LEVELS:
                        for suf in ('rank', 'prob', 'top1'):
                            acc[f'maia{lv}_{suf}'] = []
                if args.maia2:
                    for lv in MAIA2_PROBES:
                        for suf in ('rank', 'prob', 'top1'):
                            acc[f'maia2{lv}_{suf}'] = []
                if args.maia3:
                    for lv in MAIA3_PROBES:
                        for suf in ('rank', 'prob', 'top1'):
                            acc[f'maia3_{lv}_{suf}'] = []
                # derived ladder features are registered on first use so adding
                # one to maia_features() needs no change here
                suffixes = ('_move_rating', '_argmax_level', '_max_prob',
                            '_entropy', '_prob_slope', '_monotonicity',
                            '_slope_norm', '_rating_gap')
                for pref, on in (('maia', args.maia1), ('maia2', args.maia2),
                                 ('maia3', args.maia3)):
                    if on:
                        for suf in suffixes:
                            acc[pref + suf] = []
                sides = []

                we = int(meta['white_elo']) if str(meta['white_elo']).isdigit() else None
                be = int(meta['black_elo']) if str(meta['black_elo']).isdigit() else None

                board = game.board()
                for i, real_mv in enumerate(moves):
                    ev = chess.Move.from_uci(meta['eval_uci'][i])
                    if ev not in board.legal_moves:
                        ev = real_mv
                    sides.append('W' if board.turn == chess.WHITE else 'B')
                    elo = we if board.turn == chess.WHITE else be

                    cands20 = []
                    for d in SF_DEPTHS:
                        f, cands = sf_features(sf, board, ev, d)
                        for m in METRICS:
                            acc[f'SF_D{d}_{m}'].append(f[m])
                        if d == 20:
                            cands20 = cands

                    fen = board.fen()

                    if ladder is not None:
                        pol = ladder.policy(fen)
                        for k, v in maia_features(pol, ev.uci(), elo).items():
                            acc.setdefault(k, []).append(v)
                        # Ease per Maia level: Stockfish supplies move quality
                        # (Q), Maia supplies how likely a human of that strength
                        # is to pick each move (P).
                        for lv in MAIA_LEVELS:
                            pl = pol.get(lv, {})
                            e = ease([(pl.get(u, 0.0), q) for u, q in cands20]) \
                                if cands20 else float('nan')
                            acc.setdefault(f'ease{lv}', []).append(e)
                        acc.setdefault('ease_slope', []).append(
                            acc[f'ease{MAIA_LEVELS[-1]}'][-1]
                            - acc[f'ease{MAIA_LEVELS[0]}'][-1])

                    if ladder3 is not None:
                        pol3 = ladder3.policy(board, elo_oppo=(
                            be if board.turn == chess.WHITE else we))
                        for k, v in maia_features(pol3, ev.uci(), elo,
                                                  levels=MAIA3_PROBES,
                                                  prefix='maia3_').items():
                            acc.setdefault(k, []).append(v)

                    if ladder2 is not None:
                        elo_opp = be if board.turn == chess.WHITE else we
                        pol2 = ladder2.policy(fen, elo_oppo=elo_opp)
                        for k, v in maia_features(pol2, ev.uci(), elo,
                                                  levels=MAIA2_PROBES,
                                                  prefix='maia2').items():
                            acc.setdefault(k, []).append(v)
                        for lv in MAIA2_PROBES:
                            pl = pol2.get(lv, {})
                            e = ease([(pl.get(u, 0.0), q) for u, q in cands20]) \
                                if cands20 else float('nan')
                            acc.setdefault(f'ease2_{lv}', []).append(e)
                        acc.setdefault('ease2_slope', []).append(
                            acc[f'ease2_{MAIA2_PROBES[-1]}'][-1]
                            - acc[f'ease2_{MAIA2_PROBES[0]}'][-1])

                    board.push(real_mv)

                # Irwin channel 9: WCL relative to this game's own mean WCL
                # (AnalysedGame.wclAverage). Game-relative, so it only exists
                # once the whole game has been scored.
                for d in SF_DEPTHS:
                    wcls = acc[f'SF_D{d}_WCL']
                    known = [w for w in wcls if w is not None]
                    mean_wcl = float(np.mean(known)) if known else None
                    acc[f'SF_D{d}_WCLdev'] = [
                        (w - mean_wcl) if (w is not None and mean_wcl is not None)
                        else None for w in wcls]

                # Read metadata defensively. Shards differ in what they carry:
                # the validation set has no injected cheater, so no
                # `cheater_side` and no per-move cheat counts, and it adds
                # side-level targets instead. Requiring a field that only some
                # shards have crashed the validation shard 285 times over eight
                # hours while the poll loop dutifully restarted it.
                row = {
                    'schema': FEATURE_SCHEMA,
                    'game_id': gid, 'site': meta.get('site', ''),
                    'phase': meta.get('phase', 'unknown'),
                    'cheater_side': meta.get('cheater_side', 'none'),
                    'white_elo': meta.get('white_elo'),
                    'black_elo': meta.get('black_elo'),
                    'time_control': meta.get('time_control', ''),
                    'moves_count': meta['moves_count'],
                    'Side': sides,
                    'white_labels': meta.get('white_labels', [0] * len(moves)),
                    'black_labels': meta.get('black_labels', [0] * len(moves)),
                    'cheat_moves_white': meta.get('cheat_moves_white', 0),
                    'cheat_moves_black': meta.get('cheat_moves_black', 0),
                }
                # carry through any side-level targets and provenance the shard
                # supplies, so the loader can use them
                for k in ('game_target_white', 'game_target_black',
                          'banned_side', 'source', 'band'):
                    if k in meta:
                        row[k] = meta[k]
                row.update(acc)
                fout.write(json.dumps(row) + '\n')
                fout.flush()
                n_done += 1
                el = time.time() - t0
                print(f'  g{gid} {meta["phase"]:5s} plies={len(moves):3d}  '
                      f'[{n_done} done, {el:.0f}s, {el/max(n_done,1):.1f}s/game]')
    finally:
        sf.quit()
        if ladder is not None:
            ladder.close()
        if ladder2 is not None:
            ladder2.close()
        if ladder3 is not None:
            ladder3.close()

    print(f'\n  extracted {n_done} games -> {args.out}')


if __name__ == '__main__':
    main()
