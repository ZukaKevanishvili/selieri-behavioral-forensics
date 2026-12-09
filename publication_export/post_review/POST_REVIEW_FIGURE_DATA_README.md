# Post-review figure data — provenance and scope

Figure inputs for the seven reviewer-requested additions. **No model was
retrained to produce this export**; everything is read from results already on
disk. Regenerate with `python study/export_post_review_data.py` — it is
deterministic.

---

## Data kinds

| Kind | Meaning | Which requests |
|---|---|---|
| **A. SAVED MODEL PREDICTIONS** | Per-ply scores written to disk by the run and read back verbatim | req 1 only |
| **B. FROZEN AGGREGATE** | Final numbers copied verbatim from the result JSONs, because per-ply predictions were not retained | reqs 2, 3, 4, 5, 6 |
| **C. DERIVED CURVE** | ROC points computed from (A) by a deterministic transform, no model involved | req 1 |

**Only the architecture-robustness experiment retained per-ply predictions.** For
reqs 2–5 the runs kept aggregates only, so full ROC curves are not
reconstructible for them; plot those as point estimates with clustered
confidence intervals, which every file supplies. Req 6's per-ply data already
exists one directory up as `q1_per_ply_predictions.csv`.

---

## Files

### Req 1 — architecture robustness (kinds A + C)

**`r1_architecture_per_ply_predictions.csv`** — 10,695 rows, the same Q1 test
fold. Columns: `row`, `player_id` (anonymised, the clustering unit),
`true_label`, and four score columns:
`score_hist_gradient_boosting__sf`, `score_hist_gradient_boosting__sf+maia2`,
`score_mlp__sf`, `score_mlp__sf+maia2`. Scores are the mean of 3 seeds.
Sufficient to reconstruct ROC, partial ROC and any operating point exactly, and
to rebuild clustered intervals by resampling `player_id`.

**`r1_architecture_roc_points.csv`** — 1,600 rows, ROC points thinned to 400 per
curve for plotting. Columns: `classifier`, `stack`, `fpr`, `tpr`, `threshold`.

**`r1_architecture_summary.json`** — AUCs and paired deltas with clustered CIs,
plus the BiLSTM reference for comparison.

> **Plotting caution.** The two per-ply classifiers have **no sequence context by
> design**. Their absolute AUCs (0.72–0.89) are not comparable to the BiLSTM's
> 0.95, and the paired deltas (+0.09, +0.14) are not comparable to the BiLSTM's
> +0.0155. Plot them as a separate panel or clearly separated group; do not put
> all three on one axis in a way that implies the effect is nine times larger.
> What replicates is direction and significance.

### Req 2 — non-inferiority (kind B)

**`r2_noninferiority.csv` / `.json`** — two rows (in-support, all-bands) with
`auc_synthetic`, `auc_real`, the paired difference and its CI, p, the one-sided
95% lower bound, the predefined margin, and the two boolean verdicts.

Recommended figure: a forest plot of the paired difference with the margin drawn
as a vertical rule at −0.01 and zero marked. The in-support interval sits inside
the margin; the all-bands interval does not.

### Req 3 — attribution CIs (kind B)

**`r3_attribution_domain_cheat.csv` / `.json`** — one row per feature family with
DOMAIN AUC and CI, CHEAT AUC and CI, and the joint-bootstrapped D−C with CI and p.

Recommended figure: paired dumbbell or two-panel forest; the sign of D−C is the
message. Note in the caption that the two AUCs were bootstrapped **jointly**
because the tasks share real games.

### Req 4 — causal shortcut ablation (kind B)

**`r4_shortcut_causal_stacks.csv`** — 6 rows (3 stacks × 2 aggregations) with
`n_cols`, `n_units`, `n_positive`, AUC and CI.
**`r4_shortcut_causal_contrasts.csv`** — 12 rows: the three paired contrasts per
aggregation with CI and p, plus three `RECOVERY` rows per aggregation
(collapse, recovered, fraction).

Recommended figure: a three-bar panel per aggregation with CIs, example level
beside move level. **Both aggregations must be shown** — recovery is 98.0% at
example level and 59.4% per ply, and showing only the first would overstate the
result.

### Req 5 — dose-response (kind B)

**`r5_dose_response.csv`** — 5 rows, one per assistance rate, sorted ascending.
Carries both stacks' AUC with CIs, the paired delta with CI and p, and
`tpr_at_fpr1` for each stack plus the gain.

Recommended figure: two panels sharing an x-axis (assistance rate) — AUC with CI
ribbons on top, TPR at 1% FPR below. The second panel is the one that shows the
monotone operational gain; the first is roughly flat.

### Req 6 — error analysis (kind B, per-ply available elsewhere)

**`r6_confusion_at_1pct_fpr.csv`** — threshold, TP/FP/FN/TN, TPR, FPR,
precision, FNR for both stacks at a matched 1% false-positive budget.
**`r6_maia2_delta_groups.csv`** — the three move groups (rescued by Maia-2,
missed by both, newly false-flagged) with median feature values. This is the
mechanism table.
**`r6_by_band_at_1pct_fpr.csv`** — TPR and FPR per rating band for both stacks.
**`r6_error_analysis.json`** — everything above plus the full error profiles and
the false-positive concentration statistics.

Per-ply predictions for this analysis are
`publication_export/q1_per_ply_predictions.csv` (from the first export).

---

## Experimental conditions

All post-review experiments reuse the **frozen split (seed 42)** and the frozen
corpus. Real-arm test fold: 297 `(game, side)` examples, 10,695 plies, 497
injected, 200 players.

| request | training data | clustering unit | seeds | bootstrap reps |
|---|---|---|---|---|
| 1 architecture | real arm train fold | player | 3 | 2,000 |
| 2 non-inferiority | real arm / synthetic arm | player | 3 | 2,000 |
| 3 attribution | real arm + matched synthetic | player (union of groups) | 3 | 2,000 |
| 4 shortcut | synthetic arm | player | 3 | 2,000 |
| 5 dose-response | each rate level separately | **(game, side)** | 2 | 1,000 |
| 6 error analysis | none — frozen predictions | player | — | — |

Req 5 clusters by `(game, side)` because that subset carries no per-player
metadata; this is conservative, since it cannot merge correlated observations
that belong together.

---

## Status of these analyses

**These are reviewer-requested additions, not pre-registered confirmatory
tests.** Specifically:

* Reqs 1, 2, 3, 5 are **reviewer-requested robustness / inference
  strengthening** on the frozen corpus and split.
* Req 4 is a **reviewer-requested causal ablation**, added to convert an
  association into a causal claim.
* Req 6 is a **post-hoc mechanistic analysis** of frozen predictions.
* Req 7 is a **conceptual framework**, not an experiment.

The non-inferiority margin (δ = 0.01 AUC) was fixed **before the test was
computed**, but **after the original study** — it is a predefined margin inside a
post-hoc analysis and must not be described as pre-registered.

---

## Checksums (SHA-256, truncated; full values in `CHECKSUMS.sha256.json`)

| file | bytes | sha256 |
|---|---|---|
| `r1_architecture_per_ply_predictions.csv` | 577,246 | `a4bb500979bfc952…` |
| `r1_architecture_roc_points.csv` | 76,004 | `fbb790fc0eb252f1…` |
| `r1_architecture_summary.json` | 1,620 | `d98cfe1e7f8efbcb…` |
| `r2_noninferiority.csv` | 319 | `7b5b1573f0dfd0d4…` |
| `r2_noninferiority.json` | 785 | `f2abaeb35ccc90c9…` |
| `r3_attribution_domain_cheat.csv` | 494 | `5cb1ed01f76b98b4…` |
| `r3_attribution_domain_cheat.json` | 2,739 | `4aae09119f3e0ee7…` |
| `r4_shortcut_causal_stacks.csv` | 466 | `29ec7c512c4340d9…` |
| `r4_shortcut_causal_contrasts.csv` | 773 | `0a78f6baf9651d1a…` |
| `r4_shortcut_causal.json` | 6,535 | `2072d8dc364edd1f…` |
| `r5_dose_response.csv` | 910 | `b46bfd3cd7b8422c…` |
| `r5_dose_response.json` | 7,180 | `6f0f064534f0c783…` |
| `r6_confusion_at_1pct_fpr.csv` | 232 | `a08643176516157b…` |
| `r6_maia2_delta_groups.csv` | 350 | `d869bf7db62a305d…` |
| `r6_by_band_at_1pct_fpr.csv` | 343 | `45d944b42827da4d…` |
| `r6_error_analysis.json` | 10,650 | `4b75f47ad6e219d0…` |

Source result files: `study_data/REVIEWER_RESULTS.json`,
`study_data/FINAL_shortcut_causal.json`, `study_data/FINAL_dose_response.json`,
`publication_export/error_analysis.json`, and `study_data/arch_*.npy`.
