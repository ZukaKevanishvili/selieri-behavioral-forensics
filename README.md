# Behavioral Forensics for Computer-Assisted Chess: code and data

Code, frozen prediction exports and revision analyses for

> Z. Kevanishvili and M. Iavich, "Behavioral Forensics for Computer-Assisted
> Chess: Human-Likeness, Synthetic Transfer, and Shortcut Learning",
> Computers, Materials & Continua (under review).

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Every script used to build the corpus, extract features, train and evaluate the detectors, run the robustness and revision analyses, and draw the figures. |
| `publication_export/` | The frozen publication export: per-ply test predictions of all Q1 stacks, the inputs of the conjunction analysis, the structure of the weak-label external set, and the aggregates behind every table and figure of the submitted manuscript. `FIGURE_DATA_README.md` maps each file to the paper. `post_review/` holds the analyses added in the first review round. |
| `revision_analyses/` | Results of the analyses added in this revision (`R2_*.json`), and the BiLSTM weights retrained on the frozen split that they use (`models/`, three seeds per stack, each with its training-fold standardization). |
| `MANIFEST.sha256.json` | SHA-256 of every file in this repository. |

## Revision analyses and the scripts that produce them

| Manuscript | Result file | Script |
|---|---|---|
| Section 8.1, Table 3: thresholds fixed on validation data, PPV at assumed prevalences, reproduction of the frozen test scores, split audit | `R2_Q1_RESULTS.json` | `code/review2_q1.py` |
| Section 8.3, Figure 4: gradient-boosted trees with neighboring plies and whole-side summaries | `R2_EXTRA_RESULTS.json` (`context`) | `code/review2_extra.py --what context` |
| Section 10.2: equivalence margin sensitivity, TPR at a validation-fixed 1% FPR | `R2_EXTRA_RESULTS.json` (`interchange`) | `code/review2_extra.py --what interchange` |
| Section 12, Table 12: external AUC without the 13 doubly sanctioned games | `R2_EXTRA_RESULTS.json` (`external`) | `code/review2_extra.py --what external` |
| Section 13: split by connected component of the player-game graph | `R2_component_split.json` | `code/review2_component_split.py` |
| Section 13: independent Leela assistance policy | `R2_leela.json` | `code/inject_leela.py`, `code/review2_leela_pipeline.py`, `code/review2_leela_eval.py` |
| Section 15: real games from November 2026 | `R2_temporal.json` | `code/review2_temporal.py` |

None of these analyses changes a frozen result; they write only to
`study_data/review2/`.

## Reproducing

Software used: Python 3.12, PyTorch 2.8 (CPU), python-chess 1.11, NumPy 2.3,
scikit-learn 1.8, SciPy 1.16, pandas 2.3, matplotlib 3.10, zstandard 0.25,
requests 2.34, the `maia2` package 0.11 and the Maia-3 5M checkpoint
(`UofTCSSLab/Maia3-5M` on Hugging Face), Stockfish 17.1, and lc0 0.31.2 with
the Maia-1 networks (1100 to 1900) and, for the Leela policy only, the
`t1-256x10-distilled-swa-2432500` network.

The scripts expect this layout, relative to `code/`:
`../stockfish/stockfish.exe`, `../Lc0/lc0.exe`, `../maia_weights/`, and a data
directory `../study_data/`.

1. Corpus. `build_corpus.sh` samples real rapid/classical games from the
   Lichess open database (CC0) by rating band with `fetch_lichess.py`
   (2017-04, and 2017-06 for the high-rating widening in `fetch_highelo.sh`),
   generates synthetic, matched synthetic and played-out hybrid games, and
   injects matched counterfactual engine moves with `inject_cheat.py`.
   `check_banned.py` and `split_banned.py` build the weak-label external set.
2. Features. `extract_features.py` (driven by `extract_v2.sh`) computes the
   Stockfish, Maia-1, Maia-2 and Maia-3 features for every ply.
3. Analyses. `final_q1q3.py` (Q1, Q3), `dose_eval.py` (assistance intensity),
   `transfer_by_band.py` and `q2_attribution.py` (Q2), `shortcut_example_level.py`
   and `audit_maia1_leak.py` (shortcut), `eval_validation.py` (external
   validation), `reviewer_experiments.py` (first review round) and the
   `review2_*` scripts (this revision). Inference throughout uses the
   player-clustered bootstrap in `clustered.py`.
4. Figures. `make_figures.py` redraws every figure from `publication_export/`
   and `revision_analyses/`.

## Data and privacy

Game records come from the public Lichess database and can be re-sampled with
the fetch scripts above. Lichess account names, game URLs and raw PGN files
are not included, because the external set labels accounts that Lichess later
closed. Player, account and game identifiers in `publication_export/` are
stable pseudonyms keyed with a secret that is not published, so joins across
files work but the pseudonyms cannot be recomputed from account names. The
export scripts in `code/` show the pseudonym scheme used for the internal,
unpublished copy.
