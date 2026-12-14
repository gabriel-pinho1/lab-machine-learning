from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import time
import warnings

from aux import OrdinalClassifier, log_experiment, read_table
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from train_forest_Dinis import engineer_features as engineer_features_rf
from train_HGB import engineer_features_hgb

# ==============================================================================
# HARDCODED BEST HYPERPARAMETERS (verified from experiment_registry.csv)
# ==============================================================================
BEST_RF_CFGS = {
    "group_0": {
        "clusters": [0],
        "params": {
            "class_weight": "balanced_subsample",
            "max_depth": 5,
            "min_samples_leaf": 10,
            "max_features": "sqrt",
        },
    },
    "group_4": {
        "clusters": [4],
        "params": {
            "class_weight": "balanced_subsample",
            "max_depth": 5,
            "min_samples_leaf": 8,
            "max_features": "sqrt",
        },
    },
    "group_5": {
        "clusters": [5],
        "params": {
            "class_weight": "balanced",
            "max_depth": 5,
            "min_samples_leaf": 10,
            "max_features": "sqrt",
        },
    },
    "group_1_2_3": {
        "clusters": [1, 2, 3],
        "params": {
            "class_weight": "balanced",
            "max_depth": 5,
            "min_samples_leaf": 8,
            "max_features": "sqrt",
        },
    },
}

BEST_HGB_CFG = {
    "learning_rate": 0.03,
    "max_iter": 100,
    "max_leaf_nodes": 12,
    "min_samples_leaf": 12,
    "l2_regularization": 4.0,
    "max_bins": 64,
    "weight_power": 0.75,
}


def _compute_smoothed_sample_weights(y: np.ndarray, power: float) -> np.ndarray:
    counts = np.maximum(np.bincount(y, minlength=4).astype(float), 1.0)
    weights_per_class = (len(y) / (4.0 * counts)) ** power
    return weights_per_class[y]


def train_rf_hardcoded(
    X_rf: pd.DataFrame,
    Y_all: pd.Series,
    clusters_all: np.ndarray,
    cv_splits: list,
    random_state: int = 42,
) -> tuple[dict, np.ndarray, np.ndarray]:
    # Trains the 4 spatial cluster specialists directly with fixed hyperparameters
    n_val_total = sum(len(val_idx) for _, val_idx in cv_splits)
    y_true_oof = np.concatenate([Y_all.iloc[val_idx].values for _, val_idx in cv_splits])
    probs_rf_oof = np.zeros((n_val_total, 4), dtype=float)

    val_offsets = []
    offset = 0
    for _, val_idx in cv_splits:
        val_offsets.append((val_idx, offset))
        offset += len(val_idx)

    fitted_models = {}
    for group_name, spec in BEST_RF_CFGS.items():
        c_list = spec["clusters"]
        params = spec["params"]

        # Out-of-fold validation predictions
        for (train_idx, _), (val_idx, start_pos) in zip(cv_splits, val_offsets):
            tr_sub = train_idx[np.isin(clusters_all[train_idx], c_list)]
            va_sub_local = np.where(np.isin(clusters_all[val_idx], c_list))[0]
            va_sub = val_idx[va_sub_local]
            if len(va_sub) == 0:
                continue

            clf = RandomForestClassifier(
                n_estimators=350,
                criterion="gini",
                random_state=random_state,
                n_jobs=-1,
                **params,
            )
            clf.fit(X_rf.iloc[tr_sub], Y_all.iloc[tr_sub].values)

            sub_probs = clf.predict_proba(X_rf.iloc[va_sub])
            aligned_probs = np.zeros((len(va_sub), 4), dtype=float)
            for cls_idx, cls_label in enumerate(clf.classes_):
                aligned_probs[:, int(cls_label)] = sub_probs[:, cls_idx]

            probs_rf_oof[start_pos + va_sub_local] = aligned_probs

        # Final specialist fitted on 100% of available data for this cluster group
        full_mask = np.isin(clusters_all, c_list)
        final_clf = RandomForestClassifier(
            n_estimators=400,
            criterion="gini",
            random_state=random_state,
            n_jobs=-1,
            **params,
        )
        final_clf.fit(X_rf.iloc[full_mask], Y_all.iloc[full_mask].values)
        fitted_models[group_name] = {"clusters": c_list, "estimator": final_clf}

    rf_artifact = {"models": fitted_models, "cols": list(X_rf.columns)}
    return rf_artifact, y_true_oof, probs_rf_oof


def train_hgb_hardcoded(
    X_hgb: pd.DataFrame,
    Y_all: pd.Series,
    cv_splits: list,
    random_state: int = 42,
) -> tuple[dict, np.ndarray]:
    # Trains the global HGB directly with fixed hyperparameters and smoothed sample weights
    wp = BEST_HGB_CFG["weight_power"]
    hgb_params = {k: v for k, v in BEST_HGB_CFG.items() if k != "weight_power"}

    oof_probs = []
    for train_idx, val_idx in cv_splits:
        y_tr = Y_all.iloc[train_idx].values
        sw = _compute_smoothed_sample_weights(y_tr, power=wp)

        clf = HistGradientBoostingClassifier(
            early_stopping=False,
            random_state=random_state,
            **hgb_params,
        )
        clf.fit(X_hgb.iloc[train_idx], y_tr, sample_weight=sw)
        oof_probs.append(clf.predict_proba(X_hgb.iloc[val_idx]))

    probs_hgb_oof = np.concatenate(oof_probs, axis=0)

    # Final HGB fitted on 100% of historical data
    sw_full = _compute_smoothed_sample_weights(Y_all.values, power=wp)
    final_hgb = HistGradientBoostingClassifier(
        early_stopping=False,
        random_state=random_state,
        **hgb_params,
    )
    final_hgb.fit(X_hgb, Y_all.values, sample_weight=sw_full)

    hgb_artifact = {"model": final_hgb, "cols": list(X_hgb.columns)}
    return hgb_artifact, probs_hgb_oof


def train_ordinal_hgb_hardcoded(
    X_hgb: pd.DataFrame,
    Y_all: pd.Series,
    cv_splits: list,
    random_state: int = 42,
) -> tuple[OrdinalClassifier, np.ndarray]:
    # Uses Ordinal-HGB (which consistently outperformed Ordinal-RF) with class_weight=None
    # so cumulative threshold probabilities remain naturally ordered
    base_clf = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=120,
        max_leaf_nodes=10,
        min_samples_leaf=15,
        l2_regularization=3.0,
        max_bins=64,
        class_weight=None,
        early_stopping=False,
        random_state=random_state,
    )

    oof_probs = []
    for train_idx, val_idx in cv_splits:
        ord_clf = OrdinalClassifier(base_estimator=base_clf)
        ord_clf.fit(X_hgb.iloc[train_idx], Y_all.iloc[train_idx].values)
        oof_probs.append(ord_clf.predict_proba(X_hgb.iloc[val_idx]))

    probs_ord_oof = np.concatenate(oof_probs, axis=0)

    final_ordinal = OrdinalClassifier(base_estimator=base_clf)
    final_ordinal.fit(X_hgb, Y_all.values)
    return final_ordinal, probs_ord_oof


def _tune_single_regime_vectorized(
    y_true: np.ndarray,
    scaled_probs: np.ndarray,
) -> np.ndarray:
    # Evaluates the 3D multiplier grid simultaneously via NumPy broadcasting
    class_masks = [y_true == c for c in range(4)]
    valid_classes = [c for c in range(4) if np.sum(class_masks[c]) > 0]

    g1 = np.geomspace(2.0, 6.0, 12)
    g2 = np.geomspace(0.85, 2.4, 11)
    g3 = np.geomspace(0.9, 3.0, 11)
    w1_m, w2_m, w3_m = np.meshgrid(g1, g2, g3, indexing="ij")
    W_coarse = np.column_stack([
        np.ones(w1_m.size),
        w1_m.ravel(),
        w2_m.ravel(),
        w3_m.ravel(),
    ])

    preds_coarse = np.argmax(scaled_probs[:, None, :] * W_coarse[None, :, :], axis=2)
    recalls_coarse = np.array([
        (preds_coarse[class_masks[c]] == c).mean(axis=0)
        for c in valid_classes
    ])
    best_w = W_coarse[int(np.argmax(recalls_coarse.mean(axis=0)))]

    # Fine-tuning pass around the winning multipliers
    f1 = np.linspace(max(2.0, best_w[1] * 0.8), min(6.0, best_w[1] * 1.2), 9)
    f2 = np.linspace(max(0.85, best_w[2] * 0.85), min(2.4, best_w[2] * 1.15), 9)
    f3 = np.linspace(max(0.9, best_w[3] * 0.85), min(3.0, best_w[3] * 1.15), 9)
    fw1, fw2, fw3 = np.meshgrid(f1, f2, f3, indexing="ij")
    W_fine = np.column_stack([
        np.ones(fw1.size),
        fw1.ravel(),
        fw2.ravel(),
        fw3.ravel(),
    ])

    preds_fine = np.argmax(scaled_probs[:, None, :] * W_fine[None, :, :], axis=2)
    recalls_fine = np.array([
        (preds_fine[class_masks[c]] == c).mean(axis=0)
        for c in valid_classes
    ])
    return W_fine[int(np.argmax(recalls_fine.mean(axis=0)))]


def tune_three_model_blend_two_regimes(
    y_true: np.ndarray,
    clusters: np.ndarray,
    probs_rf: np.ndarray,
    probs_hgb: np.ndarray,
    probs_ord: np.ndarray,
) -> tuple[tuple[float, float, float], float, np.ndarray, np.ndarray, float]:
    # Splits post-training calibration into Calm [0, 5] vs Active [1, 2, 3, 4] regimes
    calm_mask = np.isin(clusters, [0, 5])
    active_mask = ~calm_mask

    weight_candidates = [
        (0.80, 0.20, 0.00),
        (0.70, 0.20, 0.10),
        (0.65, 0.20, 0.15),
        (0.60, 0.20, 0.20),
        (0.55, 0.25, 0.20),
        (0.50, 0.25, 0.25),
        (0.45, 0.25, 0.30),
        (0.40, 0.30, 0.30),
    ]

    best_weights = (0.65, 0.20, 0.15)
    best_gamma = 0.6
    best_w_calm = np.array([1.0, 1.0, 1.0, 1.0])
    best_w_active = np.array([1.0, 1.0, 1.0, 1.0])
    best_bacc = -1.0

    for w_rf, w_hgb, w_ord in weight_candidates:
        blended = w_rf * probs_rf + w_hgb * probs_hgb + w_ord * probs_ord

        for gamma in [0.6, 0.75, 0.9]:
            scaled = np.power(np.clip(blended, 1e-6, 1.0), gamma)

            w_calm = _tune_single_regime_vectorized(y_true[calm_mask], scaled[calm_mask])
            w_active = _tune_single_regime_vectorized(y_true[active_mask], scaled[active_mask])

            preds = np.zeros(len(y_true), dtype=int)
            preds[calm_mask] = np.argmax(scaled[calm_mask] * w_calm, axis=1)
            preds[active_mask] = np.argmax(scaled[active_mask] * w_active, axis=1)

            score = float(balanced_accuracy_score(y_true, preds))
            if score > best_bacc:
                best_bacc = score
                best_weights = (w_rf, w_hgb, w_ord)
                best_gamma = gamma
                best_w_calm = w_calm
                best_w_active = w_active

    return best_weights, best_gamma, best_w_calm, best_w_active, best_bacc


def evaluate_holdout_year(
    X_rf: pd.DataFrame,
    X_hgb: pd.DataFrame,
    Y_all: pd.Series,
    clusters_all: np.ndarray,
    cv_years: np.ndarray,
    best_weights: tuple[float, float, float],
    best_gamma: float,
    w_calm: np.ndarray,
    w_active: np.ndarray,
    holdout_year: int = 2020,
    random_state: int = 42,
) -> float:
    # Trains strictly on years < holdout_year and applies the frozen OOF calibration to holdout_year
    train_idx = np.where(cv_years < holdout_year)[0]
    test_idx = np.where(cv_years == holdout_year)[0]

    if len(test_idx) == 0:
        print(f"Aviso: Nenhuma amostra encontrada para o ano {holdout_year}.")
        return -1.0

    # 1. Random Forest 4-cluster specialists trained strictly before holdout_year
    probs_rf_test = np.zeros((len(test_idx), 4), dtype=float)
    for spec in BEST_RF_CFGS.values():
        c_list = spec["clusters"]
        params = spec["params"]

        tr_sub = train_idx[np.isin(clusters_all[train_idx], c_list)]
        te_sub_local = np.where(np.isin(clusters_all[test_idx], c_list))[0]
        te_sub = test_idx[te_sub_local]
        if len(te_sub) == 0:
            continue

        clf_rf = RandomForestClassifier(
            n_estimators=400,
            criterion="gini",
            random_state=random_state,
            n_jobs=-1,
            **params,
        )
        clf_rf.fit(X_rf.iloc[tr_sub], Y_all.iloc[tr_sub].values)

        sub_probs = clf_rf.predict_proba(X_rf.iloc[te_sub])
        aligned_probs = np.zeros((len(te_sub), 4), dtype=float)
        for cls_idx, cls_label in enumerate(clf_rf.classes_):
            aligned_probs[:, int(cls_label)] = sub_probs[:, cls_idx]

        probs_rf_test[te_sub_local] = aligned_probs

    # 2. Global HGB trained strictly before holdout_year
    y_tr = Y_all.iloc[train_idx].values
    wp = BEST_HGB_CFG["weight_power"]
    hgb_params = {k: v for k, v in BEST_HGB_CFG.items() if k != "weight_power"}
    sw_tr = _compute_smoothed_sample_weights(y_tr, power=wp)

    clf_hgb = HistGradientBoostingClassifier(
        early_stopping=False,
        random_state=random_state,
        **hgb_params,
    )
    clf_hgb.fit(X_hgb.iloc[train_idx], y_tr, sample_weight=sw_tr)
    probs_hgb_test = clf_hgb.predict_proba(X_hgb.iloc[test_idx])

    # 3. Ordinal-HGB trained strictly before holdout_year
    base_ord_clf = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=120,
        max_leaf_nodes=10,
        min_samples_leaf=15,
        l2_regularization=3.0,
        max_bins=64,
        class_weight=None,
        early_stopping=False,
        random_state=random_state,
    )
    clf_ord = OrdinalClassifier(base_estimator=base_ord_clf)
    clf_ord.fit(X_hgb.iloc[train_idx], y_tr)
    probs_ord_test = clf_ord.predict_proba(X_hgb.iloc[test_idx])

    # 4. Apply frozen blend weights, gamma, and 2-regime multipliers
    w_rf, w_hgb, w_ord = best_weights
    blended_test = w_rf * probs_rf_test + w_hgb * probs_hgb_test + w_ord * probs_ord_test

    y_true_test = Y_all.iloc[test_idx].values
    clusters_test = clusters_all[test_idx]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw_bacc_test = float(balanced_accuracy_score(y_true_test, np.argmax(blended_test, axis=1)))

        scaled_test = np.power(np.clip(blended_test, 1e-6, 1.0), best_gamma)
        calm_mask_test = np.isin(clusters_test, [0, 5])
        y_pred_test = np.zeros(len(y_true_test), dtype=int)
        y_pred_test[calm_mask_test] = np.argmax(scaled_test[calm_mask_test] * w_calm, axis=1)
        y_pred_test[~calm_mask_test] = np.argmax(scaled_test[~calm_mask_test] * w_active, axis=1)

        tuned_bacc_test = float(balanced_accuracy_score(y_true_test, y_pred_test))

    labels = [0, 1, 2, 3]
    support_test = {c: int(np.sum(y_true_test == c)) for c in labels}

    print("=" * 60)
    print(f"AVALIACAO HOLD-OUT FINAL - ANO DE TESTE {holdout_year} (N={len(test_idx)})")
    print("=" * 60)
    print(f"Suporte real em {holdout_year}               : {support_test}")
    print(f"BAcc Teste {holdout_year} sem calibracao      : {raw_bacc_test:.4f}")
    print(f"BAcc Teste {holdout_year} com calibracao      : {tuned_bacc_test:.4f}")
    print("=" * 60)

    print(f"\nMatriz de Confusao Teste {holdout_year} (Recall por classe):")
    print(pd.DataFrame(
        confusion_matrix(y_true_test, y_pred_test, labels=labels, normalize="true"),
        index=[f"Real_{i}" for i in labels],
        columns=[f"Prev_{i}" for i in labels],
    ).round(3), "\n")

    return tuned_bacc_test


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    Y_all = df["PN"]
    clusters_all = df["spatial_cluster"].values

    X_rf = engineer_features_rf(df)
    X_hgb = engineer_features_hgb(df)

    cv_years = df["Date"].dt.year.values
    validation_years = [2016, 2018, 2019, 2020]
    custom_cv_splits = [
        (np.where(cv_years < yr)[0], np.where(cv_years == yr)[0])
        for yr in validation_years
    ]
    val_clusters_oof = np.concatenate([clusters_all[val_idx] for _, val_idx in custom_cv_splits])

    print("Step 1/5: Training hardcoded Random Forest 4-cluster specialists...")
    rf_artifact, y_true_oof, probs_rf_oof = train_rf_hardcoded(
        X_rf, Y_all, clusters_all, custom_cv_splits
    )

    print("Step 2/5: Training hardcoded Optimized Global HGB...")
    hgb_artifact, probs_hgb_oof = train_hgb_hardcoded(X_hgb, Y_all, custom_cv_splits)

    print("Step 3/5: Training hardcoded Ordinal-HGB Classifier...")
    ord_hgb_model, probs_ord_oof = train_ordinal_hgb_hardcoded(X_hgb, Y_all, custom_cv_splits)

    print("Step 4/5: Optimizing 3-Model Blend weights, gamma, and 2-Regime multipliers...")
    best_weights, best_gamma, w_calm, w_active, tuned_bacc = tune_three_model_blend_two_regimes(
        y_true_oof, val_clusters_oof, probs_rf_oof, probs_hgb_oof, probs_ord_oof
    )

    w_rf, w_hgb, w_ord = best_weights
    blended_oof = w_rf * probs_rf_oof + w_hgb * probs_hgb_oof + w_ord * probs_ord_oof
    raw_bacc = balanced_accuracy_score(y_true_oof, np.argmax(blended_oof, axis=1))

    scaled_oof = np.power(np.clip(blended_oof, 1e-6, 1.0), best_gamma)
    calm_mask = np.isin(val_clusters_oof, [0, 5])
    y_pred_tuned = np.zeros(len(y_true_oof), dtype=int)
    y_pred_tuned[calm_mask] = np.argmax(scaled_oof[calm_mask] * w_calm, axis=1)
    y_pred_tuned[~calm_mask] = np.argmax(scaled_oof[~calm_mask] * w_active, axis=1)

    print("\n" + "=" * 60)
    print(f"Elapsed Time                       : {time.time() - t0:.1f}s")
    print(f"Optimal Weights (RF / HGB / Ord)   : {w_rf:.2f} / {w_hgb:.2f} / {w_ord:.2f} (Ordinal-HGB)")
    print(f"Gamma aprendido                    : {best_gamma:.2f}")
    print(f"BAcc Validacao sem calibracao      : {raw_bacc:.4f}")
    print(f"BAcc Validacao com calibracao      : {tuned_bacc:.4f}")
    print(f"Multiplicadores Calm [0, 5]        : {np.round(w_calm, 3)}")
    print(f"Multiplicadores Active [1, 2, 3, 4]: {np.round(w_active, 3)}")
    print("=" * 60)

    print("\nMatriz de Confusao Validacao Blend Hardcoded + 2 Regimes (Recall por classe):")
    labels = [0, 1, 2, 3]
    print(pd.DataFrame(
        confusion_matrix(y_true_oof, y_pred_tuned, labels=labels, normalize="true"),
        index=[f"Real_{i}" for i in labels],
        columns=[f"Prev_{i}" for i in labels],
    ).round(3), "\n")

    '''print("Step 5/5: Evaluating frozen model & calibration on untouched hold-out year 2020...")
    test_2020_bacc = evaluate_holdout_year(
        X_rf,
        X_hgb,
        Y_all,
        clusters_all,
        cv_years,
        best_weights,
        best_gamma,
        w_calm,
        w_active,
        holdout_year=2020,
    )'''

    blend_artifact = {
        "mode": "blend_rf_hgb_ordinal_two_regimes",
        "rf_models": rf_artifact["models"],
        "rf_cols": rf_artifact["cols"],
        "hgb_model": hgb_artifact["model"],
        "hgb_cols": hgb_artifact["cols"],
        "ordinal_model": ord_hgb_model,
        "ordinal_cols": list(X_hgb.columns),
        "weights": best_weights,
        "prob_gamma": best_gamma,
        "multipliers_calm": w_calm,
        "multipliers_active": w_active,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(blend_artifact, f)

    PREPROCESSING_TAG = (
        f"Hardcoded Blend ({w_rf:.2f} RF + {w_hgb:.2f} HGB + {w_ord:.2f} Ordinal-HGB) + "
        f"2-Regime Multipliers + gamma={best_gamma}, OOF 2016-2020"
    )
    log_experiment(
        model_type="Ensemble_RF_HGB_Ordinal",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=tuned_bacc,
        best_params={
            "weights": list(best_weights),
            "gamma": best_gamma,
            "multipliers_calm": [round(float(x), 4) for x in w_calm],
            "multipliers_active": [round(float(x), 4) for x in w_active],
            #"test_2020_bacc": round(float(test_2020_bacc), 4),
            "rf_cfgs": BEST_RF_CFGS,
            "hgb_cfg": BEST_HGB_CFG,
        },
    )


if __name__ == "__main__":
    main()
# python train_blend.py --data ../../data/classification_task2_train.csv --output ../best_model/model_blend.pkl