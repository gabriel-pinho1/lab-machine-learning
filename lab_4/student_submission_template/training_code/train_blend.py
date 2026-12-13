from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import time

from aux import log_experiment, read_table
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from train_forest_Dinis import (
    engineer_features as engineer_features_rf,
    run_four_cluster_models as run_rf_specialists,
)
from train_HGB import (
    engineer_features_hgb,
    run_optimized_hgb_global,
)


def _fast_bacc_from_masks(
    preds: np.ndarray,
    class_masks: list[np.ndarray],
    class_counts: np.ndarray,
) -> float:
    recalls = [
        np.sum(preds[m] == c) / class_counts[c]
        for c, m in enumerate(class_masks)
        if class_counts[c] > 0
    ]
    return float(np.mean(recalls))


def tune_blend_calibration(
    y_true: np.ndarray,
    probs_rf: np.ndarray,
    probs_hgb: np.ndarray,
) -> tuple[float, float, np.ndarray, float]:
    # Searches jointly for the optimal blend weight (alpha), probability power scaling (gamma),
    # and bounded class multipliers [0.9, 6.0] so all 4 classes remain active without overfitting Class 1
    class_masks = [y_true == c for c in range(4)]
    class_counts = np.array([np.sum(m) for m in class_masks], dtype=float)

    best_alpha = 0.5
    best_gamma = 1.0
    best_w = np.array([1.0, 1.0, 1.0, 1.0])
    best_bacc = -1.0

    # Bounded multiplier grid prevents collapsing any class to zero or over-predicting Class 1
    grid_1 = np.geomspace(0.9, 6.0, 13)

    for alpha in np.linspace(0.2, 0.8, 7):
        blended = alpha * probs_rf + (1.0 - alpha) * probs_hgb

        for gamma in [0.6, 0.8, 1.0]:
            scaled = np.power(np.clip(blended, 1e-6, 1.0), gamma)

            def _eval_w1_slice(w1: float) -> tuple[float, np.ndarray]:
                local_score = -1.0
                local_w = np.array([1.0, w1, 1.0, 1.0])
                for w2 in grid_1:
                    for w3 in grid_1:
                        w = np.array([1.0, w1, w2, w3])
                        preds = np.argmax(scaled * w, axis=1)
                        score = _fast_bacc_from_masks(preds, class_masks, class_counts)
                        if score > local_score:
                            local_score = score
                            local_w = w
                return local_score, local_w

            results = Parallel(n_jobs=-1)(delayed(_eval_w1_slice)(w1) for w1 in grid_1)
            for score, w in results:
                if score > best_bacc:
                    best_bacc = score
                    best_alpha = float(round(alpha, 2))
                    best_gamma = gamma
                    best_w = w

    # Fine-tuning pass around the winning alpha, gamma, and multipliers
    blended_best = best_alpha * probs_rf + (1.0 - best_alpha) * probs_hgb
    scaled_best = np.power(np.clip(blended_best, 1e-6, 1.0), best_gamma)

    fine_w1 = np.linspace(max(0.9, best_w[1] * 0.8), min(6.0, best_w[1] * 1.2), 9)
    fine_w2 = np.linspace(max(0.9, best_w[2] * 0.8), min(6.0, best_w[2] * 1.2), 9)
    fine_w3 = np.linspace(max(0.9, best_w[3] * 0.8), min(6.0, best_w[3] * 1.2), 9)

    def _eval_fine_slice(w1: float) -> tuple[float, np.ndarray]:
        local_score = -1.0
        local_w = np.array([1.0, w1, best_w[2], best_w[3]])
        for w2 in fine_w2:
            for w3 in fine_w3:
                w = np.array([1.0, w1, w2, w3])
                preds = np.argmax(scaled_best * w, axis=1)
                score = _fast_bacc_from_masks(preds, class_masks, class_counts)
                if score > local_score:
                    local_score = score
                    local_w = w
        return local_score, local_w

    fine_results = Parallel(n_jobs=-1)(delayed(_eval_fine_slice)(w1) for w1 in fine_w1)
    for score, w in fine_results:
        if score > best_bacc:
            best_bacc = score
            best_w = w

    return best_alpha, best_gamma, best_w, best_bacc


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    Y_all = df["PN"]
    clusters_all = df["spatial_cluster"].values

    # Each model family uses its tailored feature set
    X_rf = engineer_features_rf(df)
    X_hgb = engineer_features_hgb(df)

    cv_years = df["Date"].dt.year.values
    validation_years = [2016, 2018, 2019]
    custom_cv_splits = [
        (np.where(cv_years < yr)[0], np.where(cv_years == yr)[0])
        for yr in validation_years
    ]

    print("Step 1/3: Training and validating Random Forest 4-cluster specialists...")
    rf_artifact, rf_cfgs, y_true_oof, probs_rf_oof, _ = run_rf_specialists(
        X_rf, Y_all, clusters_all, custom_cv_splits
    )

    print("Step 2/3: Training and validating Optimized Global HGB...")
    hgb_artifact, hgb_cfg, _, probs_hgb_oof, _, _ = run_optimized_hgb_global(
        X_hgb, Y_all, clusters_all, custom_cv_splits
    )

    print("Step 3/3: Optimizing Blend ratio, gamma scaling, and bounded multipliers...")
    best_alpha, best_gamma, best_multipliers, tuned_bacc = tune_blend_calibration(
        y_true_oof, probs_rf_oof, probs_hgb_oof
    )

    blended_oof = best_alpha * probs_rf_oof + (1.0 - best_alpha) * probs_hgb_oof
    raw_bacc = balanced_accuracy_score(y_true_oof, np.argmax(blended_oof, axis=1))
    scaled_oof = np.power(np.clip(blended_oof, 1e-6, 1.0), best_gamma)
    y_pred_tuned = np.argmax(scaled_oof * best_multipliers, axis=1)

    print("\n" + "=" * 55)
    print(f"Elapsed Time                       : {time.time() - t0:.1f}s")
    print(f"Optimal Blend Weight (RF vs HGB)   : {best_alpha:.2f} RF + {1.0 - best_alpha:.2f} HGB")
    print(f"Gamma aprendido                    : {best_gamma:.2f}")
    print(f"BAcc Validacao sem calibracao      : {raw_bacc:.4f}")
    print(f"BAcc Validacao com calibracao      : {tuned_bacc:.4f}")
    print(f"Multiplicadores aprendidos         : {np.round(best_multipliers, 3)}")
    print("=" * 55)

    print("\nMatriz de Confusao Validacao Blend Final (Recall por classe):")
    labels = [0, 1, 2, 3]
    print(pd.DataFrame(
        confusion_matrix(y_true_oof, y_pred_tuned, labels=labels, normalize="true"),
        index=[f"Real_{i}" for i in labels],
        columns=[f"Prev_{i}" for i in labels],
    ).round(3), "\n")

    # Packages both model families, their respective column lists, and calibration parameters
    blend_artifact = {
        "mode": "blend_rf_specialists_plus_hgb_global",
        "rf_models": rf_artifact["models"],
        "rf_cols": rf_artifact["cols"],
        "hgb_model": hgb_artifact["model"],
        "hgb_cols": hgb_artifact["cols"],
        "rf_weight": best_alpha,
        "prob_gamma": best_gamma,
        "class_multipliers": best_multipliers,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(blend_artifact, f)

    PREPROCESSING_TAG = (
        f"Blend ({best_alpha:.2f} RF-4Cluster + {1.0 - best_alpha:.2f} HGB-Global) + gamma={best_gamma}"
    )
    log_experiment(
        model_type="Ensemble_RF_HGB",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=tuned_bacc,
        best_params={
            "rf_weight": best_alpha,
            "gamma": best_gamma,
            "multipliers": [round(float(x), 4) for x in best_multipliers],
            "rf_cfgs": rf_cfgs,
            "hgb_cfg": hgb_cfg,
        },
    )


if __name__ == "__main__":
    main()
# python train_blend.py --data ../../data/classification_task2_train.csv --output ../best_model/model_blend.pkl