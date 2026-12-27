"""Repeated nested cross-validation for classifying CSVD-CI vs. CSVD-CN.

Implements the seven L2-regularized logistic regression models evaluated in the
manuscript: five primary models (Clinical, Structure, Topology, MIND, and
Clinical + MIND) and two lesion-burden sensitivity models (Clinical + Lesion
and Clinical + Lesion + MIND).
"""

import argparse
import json
import os
import warnings
from pathlib import Path

for _env_var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 20260705

CLINICAL_COLS = [
    "age",
    "sex_male",
    "education_years",
    "hypertension",
    "diabetes",
    "hyperlipidemia",
    "triglycerides_mmol_l",
    "smoking",
]

LESION_COLS = [
    "log_wmh",
    "lacune_count",
    "cmb_count",
]

MODEL_SPECS = {
    "Clinical": (CLINICAL_COLS, None),
    "Structure": ([], "structure"),
    "Topology": ([], "topology"),
    "MIND": ([], "mind"),
    "Clinical + MIND": (CLINICAL_COLS, "mind"),
    "Clinical + Lesion": (CLINICAL_COLS + LESION_COLS, None),
    "Clinical + Lesion + MIND": (CLINICAL_COLS + LESION_COLS, "mind"),
}

K_GRIDS = {
    "structure": [20, 50, 100, 200, "all"],
    "topology": [20, 50, 100, "all"],
    "mind": [50, 100, 200, 500, 1000, "all"],
}

C_GRID = [0.01, 0.1, 1.0, 10.0]


def read_indexed_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig").set_index(
        "participant_id", verify_integrity=True
    )


def load_mind_edges(data_dir: Path, participant_ids: pd.Index) -> pd.DataFrame:
    """Load unique upper-triangular MIND edges from per-subject matrices or a CSV."""
    edges_csv = data_dir / "mind_edges.csv"
    matrices_dir = data_dir / "mind_matrices"

    if matrices_dir.is_dir():
        edge_rows = []
        region_labels = None
        triu_i = triu_j = None

        for pid in participant_ids:
            mat_path = matrices_dir / f"{pid}_MIND_matrix.csv"
            mat_df = pd.read_csv(mat_path, index_col=0)
            if mat_df.shape[0] != mat_df.shape[1] or list(mat_df.index) != list(
                mat_df.columns
            ):
                raise ValueError(f"Invalid MIND matrix shape or labels for {pid}.")
            if region_labels is None:
                region_labels = list(mat_df.index)
                triu_i, triu_j = np.triu_indices(len(region_labels), k=1)
            elif list(mat_df.index) != region_labels:
                raise ValueError(f"Inconsistent region order in MIND matrix for {pid}.")

            arr = mat_df.to_numpy(dtype=float)
            if not np.isfinite(arr).all() or not np.allclose(arr, arr.T, atol=1e-8):
                raise ValueError(f"Non-finite or asymmetric MIND matrix for {pid}.")
            edge_rows.append(arr[triu_i, triu_j])

        col_names = [
            f"{region_labels[i]}__{region_labels[j]}"
            for i, j in zip(triu_i, triu_j)
        ]
        return pd.DataFrame(edge_rows, index=participant_ids, columns=col_names)

    if edges_csv.is_file():
        return read_indexed_csv(edges_csv).loc[participant_ids].astype(float)

    raise FileNotFoundError(
        f"Expected either '{matrices_dir}' or '{edges_csv}' in {data_dir}."
    )


def load_dataset(data_dir: Path):
    """Load and align clinical, lesion, structural, topological, and MIND features."""
    clinical_df = read_indexed_csv(data_dir / "clinical.csv")
    participant_ids = clinical_df.index

    if "label" not in clinical_df.columns or not set(clinical_df["label"]).issubset(
        {0, 1}
    ):
        raise ValueError("clinical.csv must contain binary 'label' (0=CN, 1=CI).")

    clinical = clinical_df.copy()
    if "log_wmh" not in clinical.columns:
        if "wmh_volume_ml" not in clinical.columns:
            raise ValueError(
                "clinical.csv must include either 'log_wmh' or 'wmh_volume_ml'."
            )
        clinical["log_wmh"] = np.log1p(clinical["wmh_volume_ml"].astype(float))

    clinical_x = clinical[CLINICAL_COLS + LESION_COLS].astype(float)
    y = clinical["label"].to_numpy(dtype=int)

    structure = read_indexed_csv(data_dir / "structural_features.csv").loc[
        participant_ids
    ]
    if "eTIV" in structure.columns:
        structure = structure.drop(columns=["eTIV"])
    structure = structure.astype(float)

    topology = read_indexed_csv(data_dir / "topology_features.csv").loc[
        participant_ids
    ]
    topology = topology.astype(float)

    mind_edges = load_mind_edges(data_dir, participant_ids)

    blocks = {
        "structure": structure,
        "topology": topology,
        "mind": mind_edges,
    }
    return participant_ids.to_numpy(), y, clinical_x, blocks


def build_pipeline(n_clinical: int, n_imaging: int) -> Pipeline:
    """Build fold-isolated preprocessing, feature selection, and L2 classifier."""
    transformers = []
    if n_clinical > 0:
        clinical_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )
        transformers.append(("clinical", clinical_pipe, list(range(n_clinical))))

    if n_imaging > 0:
        imaging_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("select", SelectKBest(score_func=f_classif)),
            ]
        )
        transformers.append(
            ("imaging", imaging_pipe, list(range(n_clinical, n_clinical + n_imaging)))
        )

    classifier = LogisticRegression(
        penalty="l2",
        solver="liblinear",
        class_weight="balanced",
        max_iter=3000,
        random_state=RANDOM_SEED,
    )
    return Pipeline(
        [
            ("features", ColumnTransformer(transformers)),
            ("clf", classifier),
        ]
    )


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "AUC": roc_auc_score(y_true, y_prob),
        "AP": average_precision_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
    }


def fit_outer_fold(
    model_name: str,
    block_name: str | None,
    repeat_idx: int,
    fold_idx: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    n_clinical: int,
    n_imaging: int,
) -> dict:
    """Run inner 5-fold CV hyperparameter tuning and Youden thresholding on one outer fold."""
    inner_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED + repeat_idx * 10 + fold_idx,
    )
    pipe = build_pipeline(n_clinical, n_imaging)

    param_grid = {"clf__C": C_GRID}
    if n_imaging > 0 and block_name is not None:
        param_grid["features__imaging__select__k"] = K_GRIDS[block_name]

    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=inner_cv,
        refit=True,
        n_jobs=1,
        error_score="raise",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X[train_idx], y[train_idx])
        best_model = search.best_estimator_
        train_oof_prob = cross_val_predict(
            clone(best_model),
            X[train_idx],
            y[train_idx],
            cv=inner_cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]

    fpr, tpr, thresholds = roc_curve(y[train_idx], train_oof_prob)
    valid = np.isfinite(thresholds)
    youden_threshold = float(thresholds[valid][np.argmax((tpr - fpr)[valid])])

    test_prob = best_model.predict_proba(X[test_idx])[:, 1]
    test_pred = (test_prob >= youden_threshold).astype(int)

    return {
        "model": model_name,
        "repeat": repeat_idx,
        "fold": fold_idx,
        "test_idx": test_idx,
        "prob": test_prob,
        "pred": test_pred,
        "threshold": youden_threshold,
        "params": search.best_params_,
        "inner_auc": float(search.best_score_),
    }


def save_summary_figure(pred_df: pd.DataFrame, summary_df: pd.DataFrame, out_dir: Path):
    """Plot mean out-of-fold ROC curves and ROC-AUC summary for the five primary models."""
    primary_colors = {
        "Clinical": "#476B96",
        "Structure": "#E28E3B",
        "Topology": "#86A752",
        "MIND": "#17876C",
        "Clinical + MIND": "#324D80",
    }
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    fpr_grid = np.linspace(0.0, 1.0, 201)

    for model_name, color in primary_colors.items():
        curves = []
        aucs = []
        for _, grp in pred_df[pred_df["model"] == model_name].groupby("repeat"):
            fpr, tpr, _ = roc_curve(grp["y"], grp["probability"])
            interp_tpr = np.interp(fpr_grid, fpr, tpr)
            interp_tpr[0] = 0.0
            curves.append(interp_tpr)
            aucs.append(roc_auc_score(grp["y"], grp["probability"]))
        curves = np.asarray(curves)
        mean_tpr = curves.mean(axis=0)
        sd_tpr = curves.std(axis=0, ddof=1)
        axes[0].plot(
            fpr_grid,
            mean_tpr,
            color=color,
            lw=1.8,
            label=f"{model_name}: {np.mean(aucs):.3f} ± {np.std(aucs, ddof=1):.3f}",
        )
        axes[0].fill_between(
            fpr_grid,
            np.clip(mean_tpr - sd_tpr, 0.0, 1.0),
            np.clip(mean_tpr + sd_tpr, 0.0, 1.0),
            color=color,
            alpha=0.08,
        )

    axes[0].plot([0, 1], [0, 1], ls="--", color="gray", lw=1.0)
    axes[0].set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="A. Out-of-fold ROC curves",
    )
    axes[0].legend(fontsize=8, loc="lower right", frameon=False)

    names = list(primary_colors.keys())
    sub = summary_df.set_index("model").loc[names]
    xpos = np.arange(len(names))
    axes[1].bar(
        xpos,
        sub["AUC_mean"],
        yerr=sub["AUC_std"],
        capsize=3,
        color=[primary_colors[m] for m in names],
        alpha=0.9,
    )
    axes[1].set_xticks(xpos, names, rotation=20, ha="right")
    axes[1].set(ylim=(0.0, 1.0), ylabel="ROC-AUC (mean ± SD)", title="B. Repeat-level ROC-AUC")

    fig.tight_layout()
    fig.savefig(out_dir / "roc_and_auc_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run(data_dir: Path, out_dir: Path, n_jobs: int = 5):
    out_dir.mkdir(parents=True, exist_ok=True)
    participant_ids, y, clinical_x, blocks = load_dataset(data_dir)

    outer_cv = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=10, random_state=RANDOM_SEED
    )
    splits = [
        (i // 5 + 1, i % 5 + 1, train_idx, test_idx)
        for i, (train_idx, test_idx) in enumerate(outer_cv.split(np.zeros(len(y)), y))
    ]

    prediction_rows = []
    parameter_rows = []

    for model_name, (clin_cols, block_name) in MODEL_SPECS.items():
        x_parts = []
        if clin_cols:
            x_parts.append(clinical_x[clin_cols].to_numpy(dtype=float))
        if block_name is not None:
            x_parts.append(blocks[block_name].to_numpy(dtype=float))

        X = np.concatenate(x_parts, axis=1)
        n_clinical = len(clin_cols)
        n_imaging = blocks[block_name].shape[1] if block_name is not None else 0

        print(f"Running {model_name} (n_features={X.shape[1]})...", flush=True)
        fold_results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(fit_outer_fold)(
                model_name,
                block_name,
                rep,
                fold,
                tr,
                te,
                X,
                y,
                n_clinical,
                n_imaging,
            )
            for rep, fold, tr, te in splits
        )

        for res in fold_results:
            parameter_rows.append(
                {
                    "model": res["model"],
                    "repeat": res["repeat"],
                    "fold": res["fold"],
                    "threshold": res["threshold"],
                    "inner_auc": res["inner_auc"],
                    "params": json.dumps(res["params"]),
                }
            )
            for idx, prob, pred in zip(res["test_idx"], res["prob"], res["pred"]):
                prediction_rows.append(
                    {
                        "model": model_name,
                        "repeat": res["repeat"],
                        "fold": res["fold"],
                        "participant_id": participant_ids[idx],
                        "y": int(y[idx]),
                        "probability": float(prob),
                        "prediction": int(pred),
                        "threshold": res["threshold"],
                    }
                )

    pred_df = pd.DataFrame(prediction_rows)
    param_df = pd.DataFrame(parameter_rows)

    repeat_rows = []
    for (model_name, rep), grp in pred_df.groupby(["model", "repeat"], sort=False):
        repeat_rows.append(
            {
                "model": model_name,
                "repeat": rep,
                **compute_metrics(
                    grp["y"].to_numpy(),
                    grp["probability"].to_numpy(),
                    grp["prediction"].to_numpy(),
                ),
            }
        )

    fold_rows = []
    for (model_name, rep, fold), grp in pred_df.groupby(
        ["model", "repeat", "fold"], sort=False
    ):
        fold_rows.append(
            {
                "model": model_name,
                "repeat": rep,
                "fold": fold,
                **compute_metrics(
                    grp["y"].to_numpy(),
                    grp["probability"].to_numpy(),
                    grp["prediction"].to_numpy(),
                ),
            }
        )

    repeat_df = pd.DataFrame(repeat_rows)
    fold_df = pd.DataFrame(fold_rows)

    metric_cols = [
        "AUC",
        "AP",
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
    ]
    summary_df = repeat_df.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])
    summary_df.columns = ["_".join(col) for col in summary_df.columns]
    summary_df = summary_df.reset_index()

    paired_rows = []
    for base_name, combined_name in [
        ("Clinical", "Clinical + MIND"),
        ("Clinical + Lesion", "Clinical + Lesion + MIND"),
    ]:
        base_auc = repeat_df[repeat_df["model"] == base_name].set_index("repeat")["AUC"]
        comb_auc = repeat_df[repeat_df["model"] == combined_name].set_index("repeat")[
            "AUC"
        ]
        delta = comb_auc - base_auc
        paired_rows.append(
            {
                "comparison": f"{combined_name} - {base_name}",
                "delta_AUC_mean": float(delta.mean()),
                "delta_AUC_SD": float(delta.std()),
                "repeat_delta_min": float(delta.min()),
                "repeat_delta_max": float(delta.max()),
            }
        )
    paired_df = pd.DataFrame(paired_rows)

    pred_df.to_csv(out_dir / "outer_predictions.csv", index=False)
    param_df.to_csv(out_dir / "selected_parameters.csv", index=False)

    with pd.ExcelWriter(out_dir / "model_performance.xlsx", engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        repeat_df.to_excel(writer, sheet_name="by_repeat", index=False)
        fold_df.to_excel(writer, sheet_name="by_fold", index=False)
        paired_df.to_excel(writer, sheet_name="paired_delta_auc", index=False)
        param_df.to_excel(writer, sheet_name="selected_parameters", index=False)

    save_summary_figure(pred_df, summary_df, out_dir)
    print("\nRepeat-level summary (mean ± SD):")
    print(summary_df.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run repeated 10x5 nested cross-validation for CSVD-CI vs. CSVD-CN classification."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing clinical.csv, structural_features.csv, topology_features.csv, and mind_matrices/ (or mind_edges.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for performance tables, out-of-fold predictions, and summary figure.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=5,
        help="Number of parallel workers for outer cross-validation folds (default: 5).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.data_dir, args.output_dir, n_jobs=args.n_jobs)
