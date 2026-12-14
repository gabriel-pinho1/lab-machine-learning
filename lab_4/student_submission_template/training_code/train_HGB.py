from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import time

from aux import log_experiment, month_sine, read_table, trimester_sine
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


def engineer_features_hgb(df: pd.DataFrame) -> pd.DataFrame:
    # Copy of original data
    df = df.copy()

    # Cyclical variables
    df = month_sine(df)
    df = trimester_sine(df)

    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["YDOY_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # One-hot encoding for spatial cluster and season
    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    for s in ["Winter", "Spring", "Summer", "Fall"]:
        df[f"season_{s}"] = (df["Season"] == s).astype(float)

    # Missingness flags for satellite data
    df["CHL_valid"] = df["CHL_lag0"].notna().astype(float)
    df["PHYTO_valid"] = df["DIATO_lag0"].notna().astype(float)

    # Relevant biological variables without duplicated NANO and PICO columns
    bio_vars = ["CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO", "MICRO"]

    # Rolling means (7, 15, 30 days) and 30-day valid observation counts
    new_features = {}
    for var in bio_vars:
        cols_7 = [f"{var}_lag{i}" for i in range(8) if f"{var}_lag{i}" in df.columns]
        cols_15 = [f"{var}_lag{i}" for i in range(16) if f"{var}_lag{i}" in df.columns]
        cols_30 = [f"{var}_lag{i}" for i in range(31) if f"{var}_lag{i}" in df.columns]

        new_features[f"{var}_mean7"] = df[cols_7].mean(axis=1)
        new_features[f"{var}_mean15"] = df[cols_15].mean(axis=1)
        new_features[f"{var}_mean30"] = df[cols_30].mean(axis=1)

    chl_cols_30 = [f"CHL_lag{i}" for i in range(31) if f"CHL_lag{i}" in df.columns]
    phyto_cols_30 = [f"DIATO_lag{i}" for i in range(31) if f"DIATO_lag{i}" in df.columns]
    new_features["CHL_valid_count30"] = df[chl_cols_30].notna().sum(axis=1).astype(float)
    new_features["PHYTO_valid_count30"] = df[phyto_cols_30].notna().sum(axis=1).astype(float)

    # Physical and biological interaction features
    new_features["CHL_x_DIATO"] = new_features["CHL_mean7"] * new_features["DIATO_mean7"]
    if "SST_lag0" in df.columns and "SST_lag7" in df.columns:
        new_features["SST_diff_7"] = df["SST_lag0"] - df["SST_lag7"]
    if "SST_lag0" in df.columns and "SST_lag15" in df.columns:
        new_features["SST_diff_15"] = df["SST_lag0"] - df["SST_lag15"]
    ui_cols_15 = [f"UI_lag{i}" for i in range(16) if f"UI_lag{i}" in df.columns]
    if ui_cols_15:
        new_features["UI_sum_15"] = df[ui_cols_15].sum(axis=1)
    ui_cols_30 = [f"UI_lag{i}" for i in range(31) if f"UI_lag{i}" in df.columns]
    if ui_cols_30:
        new_features["UI_sum_30"] = df[ui_cols_30].sum(axis=1)

    df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)

    # For HGB (which evaluates all features at every split without column subsampling),
    # keeping all 46 collinear SST/UI lags adds noise. Keep only key weekly checkpoints.
    keep_phys_lags = {0, 3, 7, 14, 21, 30}
    cols_to_drop = []
    for c in df.columns:
        if "_uncertainty" in c:
            cols_to_drop.append(c)
        elif c.startswith(("NANO_", "PICO_")):
            cols_to_drop.append(c)
        elif "_lag" in c:
            lag_num = int(c.split("_lag")[1])
            if c.startswith(("SST_", "UI_")):
                if lag_num not in keep_phys_lags:
                    cols_to_drop.append(c)
            elif lag_num > 0:
                cols_to_drop.append(c)

    meta_cols = ["Date", "PN", "Year", "Month", "Day", "YDOY", "Season", "spatial_cluster"]
    all_drop = set(cols_to_drop + meta_cols)

    return df.drop(columns=[c for c in all_drop if c in df.columns])


def compute_smoothed_sample_weights(y: np.ndarray, power: float = 0.65) -> np.ndarray:
    # Smoothed inverse class frequency weights prevent boosting gradients from exploding on rare classes
    counts = np.bincount(y, minlength=4).astype(float)
    counts = np.maximum(counts, 1.0)
    weights_per_class = (len(y) / (4.0 * counts)) ** power
    return weights_per_class[y]


def selection_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    bacc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return 0.85 * bacc + 0.15 * macro_f1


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


def tune_calibrated_multipliers(
    y_true: np.ndarray,
    y_probs: np.ndarray,
) -> tuple[float, np.ndarray]:
    # Tunes a probability sharpening/flattening exponent (gamma) plus class multipliers
    # Softmax outputs in boosting are often overconfident; gamma < 1 lifts rare class probabilities
    class_masks = [y_true == c for c in range(4)]
    class_counts = np.array([np.sum(m) for m in class_masks], dtype=float)

    best_gamma = 1.0
    best_w = np.array([1.0, 1.0, 1.0, 1.0])
    best_score = _fast_bacc_from_masks(np.argmax(y_probs, axis=1), class_masks, class_counts)

    grid_1 = np.geomspace(0.8, 10.0, 14)

    for gamma in [0.5, 0.75, 1.0]:
        scaled_probs = np.power(np.clip(y_probs, 1e-6, 1.0), gamma)

        def _eval_w1_slice(w1: float) -> tuple[float, np.ndarray]:
            local_score = -1.0
            local_w = np.array([1.0, w1, 1.0, 1.0])
            for w2 in grid_1:
                for w3 in grid_1:
                    w = np.array([1.0, w1, w2, w3])
                    preds = np.argmax(scaled_probs * w, axis=1)
                    score = _fast_bacc_from_masks(preds, class_masks, class_counts)
                    if score > local_score:
                        local_score = score
                        local_w = w
            return local_score, local_w

        coarse_results = Parallel(n_jobs=-1)(delayed(_eval_w1_slice)(w1) for w1 in grid_1)
        for score, w in coarse_results:
            if score > best_score:
                best_score = score
                best_gamma = gamma
                best_w = w

    # Fine tuning around the best gamma and weights
    scaled_best = np.power(np.clip(y_probs, 1e-6, 1.0), best_gamma)
    fine_w1 = np.linspace(best_w[1] * 0.75, best_w[1] * 1.25, 9)
    fine_w2 = np.linspace(best_w[2] * 0.75, best_w[2] * 1.25, 9)
    fine_w3 = np.linspace(best_w[3] * 0.75, best_w[3] * 1.25, 9)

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
        if score > best_score:
            best_score = score
            best_w = w

    return best_gamma, best_w


# Optimized HGB: Global model with smoothed sample weights and coarse histogram bins (max_bins=32/64)
def run_optimized_hgb_global(
    X_all: pd.DataFrame,
    Y_all: pd.Series,
    clusters_all: np.ndarray,
    cv_splits: list,
    random_state: int = 42,
):
    param_grid = [
        {
            "learning_rate": lr,
            "max_iter": iters,
            "max_leaf_nodes": leaves,
            "min_samples_leaf": min_leaf,
            "l2_regularization": l2,
            "max_bins": bins,
            "weight_power": wp,
        }
        for lr in [0.03, 0.05]
        for iters in [100, 180]
        for leaves in [6, 12]
        for min_leaf in [12, 20]
        for l2 in [1.5, 4.0]
        for bins in [32, 64]
        for wp in [0.5, 0.75]
    ]

    def _eval_cfg(cfg: dict) -> tuple[float, dict]:
        wp = cfg["weight_power"]
        hgb_params = {k: v for k, v in cfg.items() if k != "weight_power"}
        oof_true, oof_pred, oof_clusters = [], [], []

        for train_idx, val_idx in cv_splits:
            y_tr = Y_all.iloc[train_idx].values
            sw = compute_smoothed_sample_weights(y_tr, power=wp)

            clf = HistGradientBoostingClassifier(
                early_stopping=False,
                random_state=random_state,
                **hgb_params,
            )
            clf.fit(X_all.iloc[train_idx], y_tr, sample_weight=sw)
            oof_true.append(Y_all.iloc[val_idx].values)
            oof_pred.append(clf.predict(X_all.iloc[val_idx]))
            oof_clusters.append(clusters_all[val_idx])

        y_t = np.concatenate(oof_true)
        y_p = np.concatenate(oof_pred)
        c_all = np.concatenate(oof_clusters)

        cluster_scores = []
        for c_id in [0, 2, 4, 5]:
            mask = c_all == c_id
            if np.sum(mask) > 0:
                cluster_scores.append(selection_metric(y_t[mask], y_p[mask]))

        return float(np.mean(cluster_scores)), cfg

    grid_results = Parallel(n_jobs=-1)(delayed(_eval_cfg)(cfg) for cfg in param_grid)
    _, best_cfg = max(grid_results, key=lambda item: item[0])

    best_wp = best_cfg["weight_power"]
    best_hgb_params = {k: v for k, v in best_cfg.items() if k != "weight_power"}

    all_y_true, all_y_probs = [], []
    for train_idx, val_idx in cv_splits:
        y_tr = Y_all.iloc[train_idx].values
        sw = compute_smoothed_sample_weights(y_tr, power=best_wp)

        model = HistGradientBoostingClassifier(
            early_stopping=False,
            random_state=random_state,
            **best_hgb_params,
        )
        model.fit(X_all.iloc[train_idx], y_tr, sample_weight=sw)
        all_y_true.append(Y_all.iloc[val_idx].values)
        all_y_probs.append(model.predict_proba(X_all.iloc[val_idx]))

    y_true_oof = np.concatenate(all_y_true)
    y_probs_oof = np.concatenate(all_y_probs, axis=0)
    best_gamma, best_multipliers = tune_calibrated_multipliers(y_true_oof, y_probs_oof)

    # Final training on 100% of available data
    sw_full = compute_smoothed_sample_weights(Y_all.values, power=best_wp)
    final_model = HistGradientBoostingClassifier(
        early_stopping=False,
        random_state=random_state,
        **best_hgb_params,
    )
    final_model.fit(X_all, Y_all.values, sample_weight=sw_full)

    artifact = {
        "mode": "single_model_calibrated",
        "model": final_model,
        "cols": list(X_all.columns),
        "prob_gamma": best_gamma,
        "class_multipliers": best_multipliers,
    }
    return artifact, best_cfg, y_true_oof, y_probs_oof, best_gamma, best_multipliers


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    Y_all = df["PN"]
    clusters_all = df["spatial_cluster"].values
    X_all = engineer_features_hgb(df)

    cv_years = df["Date"].dt.year.values
    validation_years = [2016, 2018, 2019]
    custom_cv_splits = [
        (np.where(cv_years < yr)[0], np.where(cv_years == yr)[0])
        for yr in validation_years
    ]

    artifact, best_cfg, y_true_oof, y_probs_oof, best_gamma, best_multipliers = (
        run_optimized_hgb_global(X_all, Y_all, clusters_all, custom_cv_splits)
    )

    y_pred_raw = np.argmax(y_probs_oof, axis=1)
    scaled_probs = np.power(np.clip(y_probs_oof, 1e-6, 1.0), best_gamma)
    y_pred_tuned = np.argmax(scaled_probs * best_multipliers, axis=1)

    raw_bacc = balanced_accuracy_score(y_true_oof, y_pred_raw)
    tuned_bacc = balanced_accuracy_score(y_true_oof, y_pred_tuned)

    print("=" * 55)
    print(f"Elapsed Time                       : {time.time() - t0:.1f}s")
    print(f"BAcc Validacao sem calibracao      : {raw_bacc:.4f}")
    print(f"BAcc Validacao com calibracao      : {tuned_bacc:.4f}")
    print(f"Gamma aprendido                    : {best_gamma:.2f}")
    print(f"Multiplicadores aprendidos         : {np.round(best_multipliers, 3)}")
    print("=" * 55)

    print("\nMatriz de Confusao Validacao HGB Otimizado (Recall por classe):")
    labels = [0, 1, 2, 3]
    print(pd.DataFrame(
        confusion_matrix(y_true_oof, y_pred_tuned, labels=labels, normalize="true"),
        index=[f"Real_{i}" for i in labels],
        columns=[f"Prev_{i}" for i in labels],
    ).round(3), "\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(artifact, f)

    log_experiment(
        model_type="HistGradientBoostingClassifier",
        preprocessing_tag="HGB coarse bins (32/64) + checkpoint lags + smoothed sample_weight + gamma calibration",
        val_bacc=tuned_bacc,
        best_params={
            "gamma": best_gamma,
            "multipliers": [round(float(x), 4) for x in best_multipliers],
            **best_cfg,
        },
    )


if __name__ == "__main__":
    main()
# python train_HGB.py --data ../../data/classification_task2_train.csv --output ../best_model/model_hgb.pkl

# Leitura dos dados e cria splits temporais para validação
# Enenharia de features
# Igual ao RF, com a diferença de que apenas retém os lags 0, 3, 7, 14, 21 e 30 do SST e UI

# Treina um único modelo global, com NaNs
# Atribui a cada classe um peso inversamente proporcional à sua frequência, elevado a uma potência 
# Grid search, testando múltiplos parâmetros da HGB com o objetivo de maximizar a mesma métrica da RF (0.85 BAcc + 0.15 Macro_F1)
# Guarda as previsões dos anos de validação
# Treina o modelo com os dados todos

# Testa expoentes diferentes sobre as probabilidades das classes para as aproximar, como no RF
# Depois corre um loop para obter os pesos a multiplicar sobre as probabilidades para maximizar a BAcc