# Figure data export — provenance and honest scope

Prediction-level and input-level data from the **frozen** Selieri chess
anti-cheat study, for rendering publication figures.

**Nothing was retrained, rerun, resplit or recomputed as a scientific result.**
No model was executed to produce this export. Confirmation and verification
evidence are in §5.

---

## 1. What kind of data each file is

The distinction matters and is carried through the whole export.

| Kind | Meaning | Can it change a conclusion? |
|---|---|---|
| **A. SAVED MODEL PREDICTIONS** | Per-ply scores written to disk by the frozen analysis run and read back verbatim. | No — these *are* the frozen outputs. |
| **B. DETERMINISTIC READ** | A pure function of the frozen feature/label files. No model, no fitted parameters, no randomness. | No — same input always gives the same output. |
| **C. FROZEN AGGREGATE** | Final numbers copied verbatim from `FINAL_RESULTS.json` because raw predictions were **not retained**. | No — copied, not recomputed. |

**Only Q1 has saved model predictions.** For every other analysis the frozen run
kept aggregates only. Regenerating those raw predictions would require
retraining, which the freeze forbids, so this export says so rather than
producing them.

---

## 2. Files

### Kind A — saved model predictions

**`q1_per_ply_predictions.csv`** — 10,695 rows, one per ply of the Q1 test fold.

| column | meaning |
|---|---|
| `row` | 0-based row index, matching the saved array order |
| `player_id` | anonymised stable player id (`P_<10 hex>`); the clustering unit |
| `game_id` | game index within its shard |
| `site_id` | anonymised stable game id (`G_<10 hex>`) |
| `side` | `W` or `B` — the `(game, side)` example this ply belongs to |
| `ply` | 0-based index of the ply **within that side's moves** |
| `elo` | that side's rating |
| `rating_band` | one of `1000-1300`, `1300-1600`, `1600-1900`, `1900-2200`, `2200-2600` |
| `true_label` | 1 = the scored move was the injected engine move, 0 = the player's actual move |
| `score_stockfish_all_depths` | Stockfish depths 10/15/20, 33 columns |
| `score_stockfish_all_depths_plus_maia2` | 74 columns |
| `score_stockfish_all_depths_plus_maia3` | 65 columns |
| `score_stockfish_all_depths_plus_maia2_plus_maia3` | the `clean` stack, 106 columns |
| `score_maia2_only` | 41 columns |
| `score_maia3_only` | 32 columns |

This is sufficient to reconstruct ROC and partial-ROC curves **exactly**, and to
rebuild player-clustered bootstrap intervals by resampling `player_id`.

**Two stacks in the requested list are NOT here.** The **Irwin baseline** and
**Irwin + corrected sharpness** per-ply predictions were not retained —
`ablation.py` wrote aggregates only. Their frozen metrics (AUC, CIs, FPR@90,
FPR@95, TPR@1%/5%/10% with clustered CIs) are in `ablation_aggregates.json`, so
those two points can be plotted as points with error bars but not as full ROC
curves.

**`q1_auc_crosscheck.json`** — AUC recomputed *from the exported CSV* against
the value in `FINAL_RESULTS.json`, per stack. All six match to 6 decimal places.

### Kind B — deterministic reads of frozen files

**`conjunction_inputs_real_arm.csv`** — 71,302 rows, every ply of the real arm.
Raw inputs to the descriptive engine-like/human-unlike zone analysis. No model.

| column | meaning |
|---|---|
| `player_id`, `game_id`, `side`, `ply`, `elo`, `rating_band` | identity |
| `injected_label` | 1 = injected engine move |
| `stockfish_d20_top1` | 1 if the scored move is Stockfish's depth-20 top choice (ENGINE-LIKE) |
| `maia2_prob_nearest_probe` | that move's probability under Maia-2 at the probe nearest this player's rating |
| `maia3_prob_nearest_probe` | same for Maia-3 |

HUMAN-UNLIKE in the paper is `prob < 0.10`; the frozen sweep also used 0.05 and
0.20. All three are reproducible from this file.

**`maia1_degenerate_value_rates.csv`** — 130 rows, one per (arm, Maia-1 column).
Rate at which each of the 26 leaking columns takes its degenerate value, split
by injected vs clean plies, per arm. Columns: `arm`, `column`,
`n_injected_plies`, `n_injected_degenerate`, `rate_injected`, `n_clean_plies`,
`n_clean_degenerate`, `rate_clean`, `ratio_injected_over_clean`.

Degeneracy rule as used throughout the study: `*_prob` columns degenerate at
exactly `0.0`; `*_rank` columns at rank ≥ 21 (outside lc0's listed moves);
derived columns when non-finite.

**`sanctioned_validation_structure.csv`** — 298 rows. The evaluation structure
only: `account_id` (anonymised, the clustering unit), `game_id`, `side`,
`sanctioned_label`, `same_game_pair_id`, `elo`, `moves_count`, `time_control`.
The `same_game_pair_id` is shared by the two sides of one game and is what the
paired within-game analysis pairs on.

**Detector scores for this set were NOT retained** — see Kind C below.

### Kind C — frozen aggregates (raw predictions not retained)

| file | contents |
|---|---|
| `ablation_aggregates.json` | Full ablation ladder: 13 stacks with AUC + clustered CI, FPR@90/95 with CIs, TPR@1%/5%/10% with CIs, FNR, paired deltas vs Irwin, incremental gains, TPR gain at 1% FPR, relative FPR reductions |
| `q1_q3_aggregates.json` | Q1 per stack and per band, paired deltas, Q3 trend and crossover slopes |
| `q2_transfer_by_band_aggregates.json` | Transfer per arm per band with IN/OUT support flags and clustered CIs |
| `q2_attribution_aggregates.json` | Per-family DOMAIN AUC, CHEAT AUC with CI, and D−C |
| `sanctioned_validation_aggregates.json` | Account-clustered AUC, paired within-game statistics, score means/sds per arm |
| `conjunction_aggregates.json` | Lift and odds ratio per band per model per threshold, with clustered CIs |
| `maia1_shortcut_aggregates.json` | Three-arm diagnostic AUCs plus the list of 26 leaking columns |

---

## 3. What was NOT retained, stated plainly

| Requested | Status |
|---|---|
| Q1 per-ply for Irwin and Irwin+sharpness | **NOT RETAINED** — aggregates only |
| Q2 transfer per-ply (real / synthetic / matched / hybrid on the held-out real fold) | **NOT RETAINED** — `transfer_by_band.py` kept frames in memory; would need retraining four models |
| Q2 attribution per-example DOMAIN/CHEAT scores | **NOT RETAINED** — would need retraining eight models |
| Maia-1 shortcut per-ply scores | **NOT RETAINED** — would need retraining three stacks |
| Sanctioned validation per-example detector scores | **NOT RETAINED** — would need retraining four game-level models |

In every case the frozen aggregate is exported instead, and no attempt was made
to regenerate the predictions.

**Consequence for figures.** Full ROC / partial-ROC curves can be drawn only for
the six Q1 stacks in `q1_per_ply_predictions.csv`. Every other comparison must
be plotted from point estimates with clustered confidence intervals, which the
aggregate files provide.

---

## 4. Exact experimental conditions behind the exported predictions

* **Split:** grouped by player, 70/15/15, **split seed 42** — the frozen split
  used by every confirmatory analysis. Train 1,431 / val 296 / **test 297**
  examples; cheat-side fraction 24.2% / 25.3% / 23.2%. No player appears in more
  than one fold.
* **Test fold contents:** 297 `(game, side)` examples, **10,695 plies, 497
  injected, 200 players** — real human games only.
* **Seed averaging:** each exported Q1 score is the **mean of 3 model seeds**
  (torch seeds 0, 1, 2), the same averaging used to produce the frozen results.
  Seeds are an optimiser-stability control and were never treated as
  statistical n.
* **Model:** BiLSTM over the ply sequence with a per-ply head, move mode,
  20 epochs, early stopping patience 6, Adam lr 1e-3, BCE loss, features
  standardised on the training fold only. One architecture across all stacks.
* **Feature schema:** `v2-sf-maia1-maia2-maia3`. Maia-1 appears in **no**
  exported score column.

---

## 5. Confirmation and verification

**Nothing was retrained. No model was executed during this export.**

Two checks were run and both passed:

1. **Row-order reconstruction verified.** The saved per-ply arrays carry
   `player`, `band`, `elo`, `ply` and `label` but not game/side identifiers.
   Those were attached by reconstructing the emission order from the data loader
   alone — `batches()` with `shuffle=False` walks `idx['test']` in order and
   emits each example's plies in order — and the reconstruction was then
   **verified element-by-element** against the saved `player`, `band`, `ply` and
   `label` arrays before anything was written. The export aborts on mismatch.
2. **AUC round-trip.** AUC recomputed from the exported CSV matches
   `FINAL_RESULTS.json` for all six stacks to 6 decimal places
   (`q1_auc_crosscheck.json`):

| stack | from export | frozen |
|---|---|---|
| stockfish_all_depths | 0.952607 | 0.952607 |
| stockfish_all_depths_plus_maia2 | 0.968127 | 0.968127 |
| stockfish_all_depths_plus_maia3 | 0.965824 | 0.965824 |
| stockfish_all_depths_plus_maia2_plus_maia3 | 0.960840 | 0.960840 |
| maia2_only | 0.840994 | 0.840994 |
| maia3_only | 0.843169 | 0.843169 |

### Source files

| Export | Source |
|---|---|
| `q1_per_ply_predictions.csv` | `study_data/FINAL_q1q3_frames.npz` (written by `final_q1q3.py`) + identity reconstruction via `selieri_data.load_examples` / `grouped_split(seed=42)` |
| `conjunction_inputs_real_arm.csv` | `study_data/*_v2_features.jsonl`, real arm |
| `maia1_degenerate_value_rates.csv` | `study_data/*_v2_features.jsonl`, all analysis arms |
| `sanctioned_validation_structure.csv` | `study_data/validation_banned_labels.jsonl` + `validation_banned_games.pgn` |
| all `*_aggregates.json` | `study_data/FINAL_RESULTS.json` (verbatim subtrees) |

### Anonymisation

Player, account and game identifiers are keyed stable pseudonyms (HMAC-SHA-256 with a key that is not published)
(`P_`, `A_`, `G_`, `PAIR_` prefixes). The same real identifier always maps to
the same pseudonym within and across files, so joins work; the mapping is not
reversible from this export. Lichess account names and game URLs are not
included.

### Checksums (SHA-256, first 16 hex chars; full values in `CHECKSUMS.sha256.json`)

| file | bytes | sha256 (truncated) |
|---|---|---|
| `q1_per_ply_predictions.csv` | 1,177,172 | `4a2414faead96f6b…` |
| `conjunction_inputs_real_arm.csv` | 4,828,423 | `efe7dc9ddae21dc1…` |
| `sanctioned_validation_structure.csv` | 18,066 | `b8bf544325cf0dde…` |
| `maia1_degenerate_value_rates.csv` | 8,588 | `f15c8028c97f4a5f…` |
| `ablation_aggregates.json` | 33,699 | `0ba3523804ee1005…` |
| `conjunction_aggregates.json` | 57,351 | `dd8b7aacc89da542…` |
| `q1_q3_aggregates.json` | 24,901 | `4b3c05e051cccdb8…` |
| `q2_transfer_by_band_aggregates.json` | 9,276 | `c0e4dcbbf4d6ea6e…` |
| `sanctioned_validation_aggregates.json` | 6,448 | `cec57d9bf444b1df…` |
| `maia1_shortcut_aggregates.json` | 8,162 | `c2dd7a0b6bbb3669…` |
| `q2_attribution_aggregates.json` | 1,995 | `440d25ee099d0ff8…` |
| `q1_auc_crosscheck.json` | 787 | `fbf5c3a1e0b927ad…` |

Regenerate with `python study/export_publication_data.py`. It is deterministic:
the same frozen inputs produce byte-identical outputs.

---

## 6. Cautions for figure rendering

* **Plies are not independent.** Any interval drawn from this data must
  resample `player_id` (or `account_id` for the sanctioned set), not rows. The
  frozen intervals in the aggregate files already do this.
* **Do not pool bands in the transfer figure.** Bands at or above 1900 are
  outside the Maia-1 generator's support and are extrapolation; the IN/OUT flag
  is in `q2_transfer_by_band_aggregates.json` and should be drawn explicitly,
  for example as a vertical rule at 1900.
* **Threshold metrics are noisy.** FPR at high TPR turns on a handful of scores
  near the cut. Plot the clustered CIs, which are in the aggregate files —
  reporting these as bare points is what produced a claim this study later
  withdrew.
* **The `clean` stack is not the best Q1 detector.** `stockfish_all_depths_plus_maia2`
  is (0.9681 vs 0.9608); `clean` is used for cross-domain work. Label figures
  accordingly.
