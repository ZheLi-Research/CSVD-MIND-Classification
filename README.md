# CSVD-MIND-Classification

Classification code for *"Beyond Local Atrophy: Cross-Scale Disruption of Morphometric Similarity Networks in Cognitive Impairment Associated with Cerebral Small Vessel Disease"*.

This repository provides the repeated nested cross-validation pipeline used to classify patients with cerebral small vessel disease and cognitive impairment (CSVD-CI) versus normal cognition (CSVD-CN) across clinical, conventional structural, MIND network-topology, MIND connectivity, and combined feature sets.

## Repository Contents

- `run_classification.py`: Main nested cross-validation script (`10 × 5` outer splits, inner 5-fold hyperparameter tuning and Youden threshold selection).
- `requirements.txt`: Python package dependencies.

## Models

Five primary models and two lesion-burden sensitivity models are evaluated using identical outer cross-validation splits:

1. **Clinical**: 8 demographic and vascular risk predictors (`age`, `sex_male`, `education_years`, `hypertension`, `diabetes`, `hyperlipidemia`, `triglycerides_mmol_l`, `smoking`).
2. **Structure**: 359 conventional FreeSurfer morphometric features (340 regional cortical measures across the 68 Desikan–Killiany parcels, 14 subcortical volumes, and 5 global structural metrics; `eTIV` excluded).
3. **Topology**: 211 MIND network-topology features (7 global graph metrics and 68 × 3 nodal measures: degree centrality, nodal efficiency, and mean nodal MIND similarity).
4. **MIND**: 2,278 unique upper-triangular edges from each participant's 68 × 68 individualized MIND similarity matrix.
5. **Clinical + MIND**: 8 fixed clinical predictors combined with 2,278 candidate MIND edges.
6. **Clinical + Lesion**: 8 clinical predictors plus 3 quantitative CSVD lesion-burden variables (`ln[1 + WMH volume in mL]`, `lacune_count`, `cmb_count`).
7. **Clinical + Lesion + MIND**: 11 fixed clinical and lesion-burden predictors combined with 2,278 candidate MIND edges.

All preprocessing (median imputation, z-score standardization), univariate ANOVA feature selection (`SelectKBest`), L2-regularized logistic regression tuning (`C ∈ {0.01, 0.1, 1.0, 10.0}`), and Youden-index thresholding are fitted exclusively within each outer training fold. In combined models, clinical (and lesion) predictors are retained via `ColumnTransformer`, while feature selection is applied only to candidate MIND connections.

## Environment Setup

Tested with Python 3.10.12 (also compatible with Python 3.10–3.12).

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Expected Input Data Format

Place the following files inside a single input directory (`--data-dir`), all indexed by `participant_id`:

- `clinical.csv`: `participant_id`, `label` (`0` = CSVD-CN, `1` = CSVD-CI), the 8 clinical columns listed above, and lesion columns (`wmh_volume_ml` or `log_wmh`, `lacune_count`, `cmb_count`).
- `structural_features.csv`: `participant_id` and the 359 conventional morphometric features.
- `topology_features.csv`: `participant_id` and the 211 MIND network-topology features.
- `mind_matrices/<participant_id>_MIND_matrix.csv`: Symmetric 68 × 68 MIND similarity matrices (alternatively, a pre-extracted `mind_edges.csv` table indexed by `participant_id`).

Patient-level neuroimaging and clinical data are not included in this repository due to institutional ethics and privacy restrictions and are available from the corresponding author upon reasonable request.

## Usage

```bash
python run_classification.py \
  --data-dir /path/to/data \
  --output-dir outputs \
  --n-jobs 5
```

## Outputs

- `model_performance.xlsx`: Multi-sheet workbook containing repeat-level summary (`mean` and `std` across 10 repeats for ROC-AUC, average precision, accuracy, balanced accuracy, sensitivity, and specificity), per-repeat metrics, per-fold metrics, paired ΔAUC comparisons, and selected hyperparameters.
- `outer_predictions.csv`: Out-of-fold predicted probabilities, binary predictions, and training-derived Youden thresholds for every participant, repeat, and model.
- `selected_parameters.csv`: Selected hyperparameters and inner-CV ROC-AUC per outer fold.
- `roc_and_auc_summary.png`: Mean out-of-fold ROC curves and repeat-level ROC-AUC summary for the five primary models.

## License

MIT License.
